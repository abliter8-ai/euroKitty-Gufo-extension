#include "engine.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <gufo/ext/experimental/admission_query.hpp>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "exl3/format.hpp"
#include "exl3/rocm/exl3.hpp"
#include "kernels.hpp"

namespace gufo::ext::nemochonk_exl3 {
namespace {

namespace k = kernels;
using k::D, k::EH, k::GCTL, k::GH, k::GIN, k::GOUT, k::HD, k::HP, k::ID, k::IH,
    k::KD, k::LAT, k::LinQ8, k::MAX_SPLITS, k::MAXROWS, k::NE, k::PART, k::PICK,
    k::PIK, k::PIQ, k::PIW, k::PK, k::PN, k::PV, k::QH, k::QKV, k::Read,
    k::RING, k::ROW_GAP, k::SEL, k::SLOTS, k::SPLIT, k::TOPK, k::u16, k::u32,
    k::u8, k::VD, k::VOCAB, k::Write;

constexpr float kDefaultEps = 1e-5F;
constexpr float kDefaultIndexerEps = 1e-6F;
constexpr int kAttnSub = 256;
constexpr int kNumBlocks = 40;
constexpr int kNumGdp = 32;
constexpr int kNumMqa = 8;
constexpr int kScoreKeys = 512;
constexpr std::size_t kStagingBytes = std::size_t{64} << 20;
constexpr std::size_t kWeightSlabBytes = std::size_t{64} << 20;
constexpr std::size_t kWeightSlabMaxItem = std::size_t{16} << 20;
constexpr std::size_t kTightPoolBytes = std::size_t{36} << 30;
constexpr std::size_t kAutoDenseCacheHeadroom = std::size_t{10} << 30;

void CheckHip(hipError_t rc, const char* what) {
  if (rc != hipSuccess) {
    (void)hipGetLastError();
    throw std::runtime_error(std::string("nemochonk_exl3: ") + what + ": " +
                             hipGetErrorString(rc));
  }
}

u16 FloatToBf16Host(float x) {
  const auto u = std::bit_cast<u32>(x);
  if ((u & 0x7FFFFFFFU) > 0x7F800000U)
    return static_cast<u16>((u >> 16) | 0x40U);
  return static_cast<u16>((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

float Bf16ToFloatHost(u16 b) {
  return std::bit_cast<float>(static_cast<u32>(b) << 16);
}

std::vector<float> ReadTensorFloats(const Pack& pack, std::string_view name,
                                    std::size_t expected) {
  const PackTensor* t = pack.Find(name);
  if (t == nullptr || t->Elements() != expected) {
    throw std::runtime_error("nemochonk_exl3: missing or mis-sized tensor " +
                             std::string(name));
  }
  std::vector<float> out(expected);
  if (t->dtype == DType::kF32) {
    std::memcpy(out.data(), t->data, expected * 4);
  } else if (t->dtype == DType::kBF16) {
    const auto* p = reinterpret_cast<const u16*>(t->data);
    for (std::size_t i = 0; i < expected; ++i)
      out[i] = Bf16ToFloatHost(p[i]);
  } else if (t->dtype == DType::kF16) {
    const auto* p = reinterpret_cast<const u16*>(t->data);
    for (std::size_t i = 0; i < expected; ++i)
      out[i] = HalfToFloat(p[i]);
  } else {
    throw std::runtime_error("nemochonk_exl3: unsupported float dtype on " +
                             std::string(name));
  }
  return out;
}

std::vector<u16> ReadTensorBf16(const Pack& pack, std::string_view name,
                                std::size_t expected) {
  const PackTensor* t = pack.Find(name);
  if (t == nullptr || t->Elements() != expected) {
    throw std::runtime_error("nemochonk_exl3: missing or mis-sized tensor " +
                             std::string(name));
  }
  std::vector<u16> out(expected);
  if (t->dtype == DType::kBF16) {
    std::memcpy(out.data(), t->data, expected * 2);
  } else if (t->dtype == DType::kF16) {
    const auto* p = reinterpret_cast<const u16*>(t->data);
    for (std::size_t i = 0; i < expected; ++i)
      out[i] = FloatToBf16Host(HalfToFloat(p[i]));
  } else if (t->dtype == DType::kF32) {
    const auto* p = reinterpret_cast<const float*>(t->data);
    for (std::size_t i = 0; i < expected; ++i)
      out[i] = FloatToBf16Host(p[i]);
  } else {
    throw std::runtime_error("nemochonk_exl3: unsupported BF16 dtype on " +
                             std::string(name));
  }
  return out;
}

}  // namespace

/// Queries effective host/UMA memory headroom, honoring Linux cgroup v2
/// `memory.max - memory.current` so 32 GB laptop containers (`--memory=30g`)
/// skip optional Q8 prefill caches automatically.
std::size_t QueryEffectiveHeadroomBytes() {
  std::size_t best = std::size_t{1} << 40;
  std::size_t free_b = 0, total_b = 0;
  if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && free_b > 0)
    best = std::min(best, free_b);
  if (const auto adm = gufo::hip::QueryAdmissionMemory())
    best = std::min(best, adm->free_bytes);

  {
    std::ifstream meminfo("/proc/meminfo");
    std::string key;
    std::size_t val_kb = 0;
    std::string unit;
    while (meminfo >> key >> val_kb >> unit) {
      if (key == "MemAvailable:") {
        best = std::min(best, val_kb * std::size_t{1024});
        break;
      }
    }
  }
  {
    std::ifstream cg_max("/sys/fs/cgroup/memory.max");
    std::ifstream cg_cur("/sys/fs/cgroup/memory.current");
    std::string max_s;
    std::size_t cur_b = 0;
    if ((cg_max >> max_s) && max_s != "max" && (cg_cur >> cur_b)) {
      try {
        const std::size_t max_b =
            static_cast<std::size_t>(std::stoull(max_s));
        best = std::min(best, max_b > cur_b ? (max_b - cur_b) : std::size_t{0});
      } catch (...) {
      }
    }
  }
  return best;
}

namespace {

struct AnyLinear {
  bool is_exl3{false};
  rocm::Exl3Weights exl{};
  const u16* bf16{nullptr};
  int in{0};
  int out{0};
  bool allow_q8_cache{false};
  mutable bool has_q8{false};
  mutable LinQ8 q8{};
};

struct MoeLayer {
  int layer_index{-1};
  AnyLinear gate;   // [3072 -> 512] BF16
  AnyLinear down;   // [3072 -> 768] EXL3 or BF16 (s125 MTP)
  AnyLinear up;     // [768 -> 3072] EXL3 or BF16 (s125 MTP)
  AnyLinear sh_w1;  // [3072 -> 4096]
  AnyLinear sh_w2;  // [4096 -> 3072]
  rocm::Exl3Weights e1{};  // 512 experts [768 -> 4096] (mixed or uniform k2)
  rocm::Exl3Weights e2{};  // 512 experts [4096 -> 768] (mixed or uniform k2)
  const float* bias{nullptr};
  const u16* routed_norm{nullptr};
};

struct MqaLayer {
  int layer_index{-1};
  AnyLinear q_proj;     // [3072 -> 4096]
  AnyLinear k_proj;     // [3072 -> 256]
  AnyLinear v_proj;     // [3072 -> 256]
  const u16* idx_proj;  // [672, 3072] BF16: [wk(128) | wproj*scale(4, pad 32) | wq_b*qnorm_w(512)]
  AnyLinear o_proj;     // [4096 -> 3072]
  const u16* kw{nullptr};
  const u16* kb{nullptr};
  const float* c1{nullptr};
  const float* c2{nullptr};
};

struct GdpLayer {
  int layer_index{-1};
  AnyLinear q_proj;       // [3072 -> 3072]
  AnyLinear k_proj;       // [3072 -> 9216]
  AnyLinear v_proj;       // [3072 -> 4608]
  AnyLinear o_gate_proj;  // [3072 -> 1536]
  const u16* ctl_proj;    // [96, 3072] BF16: [decay_proj(24) | beta_proj(72)]
  AnyLinear o_proj;       // [1536 -> 3072]
  const u16* conv{nullptr};
  const float* a_log{nullptr};
  const float* dt_bias{nullptr};
  const u16* o_norm{nullptr};
};

struct Block {
  int layer_index{0};
  int gdp{-1};
  int mqa{-1};
  bool dense{false};
  int moe{-1};
  AnyLinear w1;
  AnyLinear w2;
  Write attn;
  Write ffn;
  Read mix;
  Read shortcut;
  Read pre;
};

constexpr std::size_t kGdpStateBytes =
    static_cast<std::size_t>(GH) * VD * KD * 4;
constexpr std::size_t kRingBytes =
    static_cast<std::size_t>(kNumGdp) * RING * QKV * 2;

}  // namespace

struct Session {
  u16* kv[kNumMqa + 1]{};
  u8* ik[kNumMqa + 1]{};
  float* is[kNumMqa + 1]{};
  float* gdp{nullptr};
  u16* ring{nullptr};
  u16* hid{nullptr};
  int pos{0};
  int hid_base{0};
  int mtp_pos{0};
  std::vector<std::int32_t> tail;
  std::vector<std::int32_t> drafted;
  std::vector<ActiveLoraTerm> lora;
};

struct Engine::Impl {
  std::shared_ptr<const Pack> pack;
  hipStream_t q{nullptr};
  int ctx{0};
  int chunk{0};
  bool has_mtp_flag{false};
  bool use_q8_cache{false};
  bool prefill_mode{false};
  float eps{kDefaultEps};
  float indexer_eps{kDefaultIndexerEps};
  float routed_scale{3.16F};
  bool router_logit_space{false};
  bool has_decay_lb{false};
  float decay_lb{-5.0F};
  float max_forget{0.1F};

  std::size_t total_device_bytes{0};
  std::size_t weight_device_bytes{0};
  std::size_t q8_cache_bytes{0};
  std::vector<void*> device_allocs;
  std::vector<void*> q8_allocs;
  std::vector<void*> pinned_allocs;
  u8* slab_ptr{nullptr};
  std::size_t slab_rem{0};
  bool slab_active{false};

  std::vector<Block> blocks;
  std::vector<GdpLayer> gdp;
  std::vector<MqaLayer> mqa;  // last entry is MTP's when has_mtp_flag
  std::vector<MoeLayer> moe;  // last entry is MTP's when has_mtp_flag

  u16* embed{nullptr};
  u16* mtp_we{nullptr};
  u16* mtp_wh{nullptr};
  AnyLinear head;
  AnyLinear mtp_fc;
  Read readout;
  Read mtp_mix, mtp_shortcut, mtp_pre, mtp_out;

  // Scratch buffers
  rocm::Exl3Scratch exl_scratch{};
  float* S{nullptr};
  u16 *A{nullptr}, *B{nullptr}, *F{nullptr}, *U0{nullptr}, *U1{nullptr},
      *H{nullptr}, *MH{nullptr};
  u16 *G{nullptr}, *O{nullptr}, *W{nullptr}, *M{nullptr}, *r_bf16{nullptr};
  __half *lat_f16{nullptr}, *moe_mid_f16{nullptr};
  float *G32{nullptr}, *AO{nullptr}, *h_mid{nullptr}, *y{nullptr}, *wt{nullptr},
      *scores{nullptr}, *probs{nullptr}, *qw{nullptr}, *logits{nullptr},
      *qs{nullptr}, *lora_tmp{nullptr};
  u8 *qx{nullptr}, *qi{nullptr}, *q8_tmp{nullptr};
  int *d_toks{nullptr}, *ids{nullptr}, *idx{nullptr}, *cnt{nullptr};
  int *moe_count{nullptr}, *moe_bounds{nullptr}, *moe_cursor{nullptr},
      *moe_xrows{nullptr}, *moe_pair_ids{nullptr}, *moe_rtiles{nullptr},
      *moe_ntiles{nullptr};
  int *pid{nullptr}, *vid{nullptr}, *h_ntiles{nullptr};
  float* host_logits{nullptr};
  u16* staging_d{nullptr};
  u8* staging_h{nullptr};

  const Session* active_session{nullptr};

  template<class T>
  T* Device(std::size_t n) {
    const std::size_t bytes = n * sizeof(T);
    if (slab_active && bytes <= kWeightSlabMaxItem) {
      const std::size_t aligned = (bytes + 255U) & ~std::size_t{255U};
      if (aligned > slab_rem) {
        void* slab = nullptr;
        CheckHip(hipMalloc(&slab, kWeightSlabBytes + 4096U),
                 "hipMalloc weight slab");
        device_allocs.push_back(slab);
        slab_ptr = static_cast<u8*>(slab);
        slab_rem = kWeightSlabBytes;
      }
      void* p = slab_ptr;
      slab_ptr += aligned;
      slab_rem -= aligned;
      total_device_bytes += bytes;
      return static_cast<T*>(p);
    }
    void* p = nullptr;
    CheckHip(hipMalloc(&p, bytes + 4096U), "hipMalloc");
    device_allocs.push_back(p);
    total_device_bytes += bytes;
    return static_cast<T*>(p);
  }

  template<class T>
  T* DeviceQ8(std::size_t n) {
    void* p = nullptr;
    CheckHip(hipMalloc(&p, n * sizeof(T) + 4096U), "hipMalloc q8 cache");
    q8_allocs.push_back(p);
    q8_cache_bytes += n * sizeof(T);
    return static_cast<T*>(p);
  }

  template<class T>
  T* Pinned(std::size_t n) {
    void* p = nullptr;
    CheckHip(hipHostMalloc(&p, n * sizeof(T), 0), "hipHostMalloc");
    pinned_allocs.push_back(p);
    return static_cast<T*>(p);
  }

  template<class T>
  T* Upload(const T* src, std::size_t n) {
    T* p = Device<T>(n);
    CheckHip(hipMemcpy(p, src, n * sizeof(T), hipMemcpyHostToDevice), "upload");
    return p;
  }

  void Sync() { CheckHip(hipStreamSynchronize(q), "stream sync"); }

  // ---- Weight Loaders ----
  AnyLinear LoadLinear(std::string_view stem, int expected_in, int expected_out,
                       bool allow_q8) {
    PackLinearView v{};
    std::string err;
    if (!pack->FindLinear(stem, static_cast<u32>(expected_in),
                          static_cast<u32>(expected_out), &v, &err)) {
      throw std::runtime_error("nemochonk_exl3: " + err);
    }
    AnyLinear res{};
    res.in = expected_in;
    res.out = expected_out;
    res.allow_q8_cache = allow_q8 && v.is_exl3;
    if (!v.is_exl3) {
      res.is_exl3 = false;
      const auto host_bf16 = ReadTensorBf16(
          *pack, std::string(stem) + ".weight",
          static_cast<std::size_t>(expected_out) * expected_in);
      res.bf16 = Upload<u16>(host_bf16.data(), host_bf16.size());
      return res;
    }

    res.is_exl3 = true;
    const std::size_t words32 = v.trellis->size_bytes / 4;
    u32* d_tiles = Device<u32>(words32);
    if (v.trellis->size_bytes <= kStagingBytes) {
      std::memcpy(staging_h, v.trellis->data, v.trellis->size_bytes);
      CheckHip(hipMemcpyAsync(staging_d, staging_h, v.trellis->size_bytes,
                              hipMemcpyHostToDevice, q),
               "stage trellis");
      const int front = rocm::Exl3DecodeSplits(
          static_cast<u32>(expected_in), static_cast<u32>(expected_out), false);
      rocm::Exl3RepackOne(staging_d, d_tiles, static_cast<u32>(expected_in),
                          static_cast<u32>(expected_out), v.k2, front, q);
      Sync();
      res.exl.front = front;
    } else {
      // Large tensor (e.g. lm_head > kStagingBytes): release staging_d while
      // holding tmp so tight 28.7 GiB APU GTT pools do not double-pay staging.
      if (staging_d != nullptr) {
        (void)hipFree(staging_d);
        staging_d = nullptr;
      }
      void* tmp = nullptr;
      CheckHip(hipMalloc(&tmp, v.trellis->size_bytes + 4096U),
               "tmp large trellis");
      for (std::size_t off = 0; off < v.trellis->size_bytes;
           off += kStagingBytes) {
        const std::size_t chunk_b =
            std::min(kStagingBytes, v.trellis->size_bytes - off);
        std::memcpy(staging_h, v.trellis->data + off, chunk_b);
        CheckHip(hipMemcpyAsync(static_cast<u8*>(tmp) + off, staging_h, chunk_b,
                                hipMemcpyHostToDevice, q),
                 "upload large trellis chunk");
        Sync();
      }
      const int front = rocm::Exl3DecodeSplits(
          static_cast<u32>(expected_in), static_cast<u32>(expected_out), false);
      rocm::Exl3RepackOne(static_cast<const u16*>(tmp), d_tiles,
                          static_cast<u32>(expected_in),
                          static_cast<u32>(expected_out), v.k2, front, q);
      Sync();
      (void)hipFree(tmp);
      void* tmp_stage = nullptr;
      CheckHip(hipMalloc(&tmp_stage, kStagingBytes + 4096U), "staging_d");
      staging_d = static_cast<u16*>(tmp_stage);
      res.exl.front = front;
    }
    res.exl.tiles = d_tiles;
    std::vector<u16> h_suh(v.suh->Elements());
    std::vector<u16> h_svh(v.svh->Elements());
    std::memcpy(h_suh.data(), v.suh->data, h_suh.size() * sizeof(u16));
    std::memcpy(h_svh.data(), v.svh->data, h_svh.size() * sizeof(u16));
    res.exl.suh = reinterpret_cast<const __half*>(
        Upload<u16>(h_suh.data(), h_suh.size()));
    res.exl.svh = reinterpret_cast<const __half*>(
        Upload<u16>(h_svh.data(), h_svh.size()));
    res.exl.in = static_cast<u32>(expected_in);
    res.exl.out = static_cast<u32>(expected_out);
    res.exl.experts = 1;
    res.exl.k2 = v.k2;
    return res;
  }

  rocm::Exl3Weights LoadExpertStack(const std::string& prefix,
                                    const char* proj_name, int expected_in,
                                    int expected_out) {
    std::vector<PackLinearView> views(NE);
    std::vector<std::uint64_t> offsets(NE);
    std::vector<std::uint8_t> k2s(NE);
    std::uint64_t total_words32 = 0;
    bool all_same_k2 = true;
    int first_k2 = -1;
    std::string err;

    for (int e = 0; e < NE; ++e) {
      const std::string stem =
          prefix + "experts." + std::to_string(e) + "." + proj_name;
      if (!pack->FindLinear(stem, static_cast<u32>(expected_in),
                            static_cast<u32>(expected_out), &views[e], &err) ||
          !views[e].is_exl3) {
        throw std::runtime_error("nemochonk_exl3: routed expert must be EXL3: " +
                                 stem + " (" + err + ")");
      }
      offsets[e] = total_words32;
      k2s[e] = static_cast<std::uint8_t>(views[e].k2);
      if (first_k2 < 0)
        first_k2 = views[e].k2;
      else if (views[e].k2 != first_k2)
        all_same_k2 = false;
      total_words32 += views[e].trellis->size_bytes / 4;
    }

    u32* d_tiles = Device<u32>(total_words32);
    const int front = rocm::Exl3DecodeSplits(
        static_cast<u32>(expected_in), static_cast<u32>(expected_out), true);

    std::vector<u16> all_suh(static_cast<std::size_t>(NE) * expected_in);
    std::vector<u16> all_svh(static_cast<std::size_t>(NE) * expected_out);

    std::size_t staged_bytes = 0;
    int batch_start = 0;
    const auto flush_batch = [&](int batch_end) {
      std::size_t total_b = 0;
      for (int e = batch_start; e < batch_end; ++e) {
        const std::size_t nb = views[e].trellis->size_bytes;
        std::memcpy(staging_h + total_b, views[e].trellis->data, nb);
        total_b += nb;
      }
      CheckHip(hipMemcpyAsync(staging_d, staging_h, total_b,
                              hipMemcpyHostToDevice, q),
               "stage expert batch");
      std::size_t off_b = 0;
      for (int e = batch_start; e < batch_end; ++e) {
        const std::size_t nb = views[e].trellis->size_bytes;
        rocm::Exl3RepackOne(
            reinterpret_cast<const u16*>(reinterpret_cast<u8*>(staging_d) +
                                         off_b),
            d_tiles + offsets[e], static_cast<u32>(expected_in),
            static_cast<u32>(expected_out), views[e].k2, front, q);
        off_b += nb;
      }
      Sync();
      staged_bytes = 0;
      batch_start = batch_end;
    };

    for (int e = 0; e < NE; ++e) {
      std::memcpy(all_suh.data() + static_cast<std::size_t>(e) * expected_in,
                  views[e].suh->data, static_cast<std::size_t>(expected_in) * 2);
      std::memcpy(all_svh.data() + static_cast<std::size_t>(e) * expected_out,
                  views[e].svh->data,
                  static_cast<std::size_t>(expected_out) * 2);
      const std::size_t nb = views[e].trellis->size_bytes;
      if (staged_bytes + nb > kStagingBytes && e > batch_start)
        flush_batch(e);
      staged_bytes += nb;
    }
    if (batch_start < NE)
      flush_batch(NE);

    rocm::Exl3Weights w{};
    w.tiles = d_tiles;
    w.suh = reinterpret_cast<const __half*>(
        Upload<u16>(all_suh.data(), all_suh.size()));
    w.svh = reinterpret_cast<const __half*>(
        Upload<u16>(all_svh.data(), all_svh.size()));
    w.in = static_cast<u32>(expected_in);
    w.out = static_cast<u32>(expected_out);
    w.experts = NE;
    w.front = front;
    if (all_same_k2) {
      w.k2 = first_k2;
    } else {
      w.k2 = 0;
      w.expert_word_offsets = Upload<std::uint64_t>(offsets.data(), NE);
      w.expert_k2 = Upload<std::uint8_t>(k2s.data(), NE);
    }
    return w;
  }

  MoeLayer LoadMoe(int layer_idx, const std::string& pfx) {
    MoeLayer m{};
    m.layer_index = layer_idx;
    m.gate = LoadLinear(pfx + "gate", D, NE, false);
    m.down = LoadLinear(pfx + "routed_expert_down_proj", D, LAT, true);
    m.up = LoadLinear(pfx + "routed_expert_up_proj", LAT, D, true);
    m.sh_w1 = LoadLinear(pfx + "shared_w1", D, EH, true);
    m.sh_w2 = LoadLinear(pfx + "shared_w2", EH, D, true);
    const auto bias_h = ReadTensorFloats(*pack, pfx + "router_biases", NE);
    m.bias = Upload<float>(bias_h.data(), NE);
    const auto norm_h =
        ReadTensorBf16(*pack, pfx + "routed_expert_norm.weight", LAT);
    m.routed_norm = Upload<u16>(norm_h.data(), LAT);
    m.e1 = LoadExpertStack(pfx, "w1", LAT, EH);
    m.e2 = LoadExpertStack(pfx, "w2", EH, LAT);
    return m;
  }

  MqaLayer LoadMqa(int layer_idx, const std::string& pfx) {
    MqaLayer m{};
    m.layer_index = layer_idx;
    m.q_proj = LoadLinear(pfx + "q_proj", D, QH * HD, true);
    m.k_proj = LoadLinear(pfx + "k_proj", D, HD, true);
    m.v_proj = LoadLinear(pfx + "v_proj", D, HD, true);
    m.o_proj = LoadLinear(pfx + "o_proj", QH * HD, D, true);

    const auto qnw =
        ReadTensorFloats(*pack, pfx + "indexer_q_input_norm.weight", D);
    const auto qnb =
        ReadTensorFloats(*pack, pfx + "indexer_q_input_norm.bias", D);
    const auto wqb = ReadTensorFloats(*pack, pfx + "indexer_wq_b.weight",
                                      static_cast<std::size_t>(IH) * ID * D);
    const auto wk = ReadTensorFloats(*pack, pfx + "indexer_wk.weight",
                                     static_cast<std::size_t>(ID) * D);
    const auto wproj = ReadTensorFloats(
        *pack, pfx + "indexer_weights_proj.weight",
        static_cast<std::size_t>(IH) * D);

    std::vector<float> c1(IH * ID), c2(IH * ID);
    for (int r = 0; r < IH * ID; ++r) {
      double sx = 0.0, sy = 0.0;
      for (int c = 0; c < D; ++c) {
        const double w = wqb[static_cast<std::size_t>(r) * D + c];
        sx += w * qnw[c];
        sy += w * qnb[c];
      }
      c1[r] = static_cast<float>(sx);
      c2[r] = static_cast<float>(sy);
    }
    m.c1 = Upload<float>(c1.data(), c1.size());
    m.c2 = Upload<float>(c2.data(), c2.size());

    const auto kw_h = ReadTensorBf16(*pack, pfx + "indexer_k_norm.weight", ID);
    const auto kb_h = ReadTensorBf16(*pack, pfx + "indexer_k_norm.bias", ID);
    m.kw = Upload<u16>(kw_h.data(), ID);
    m.kb = Upload<u16>(kb_h.data(), ID);

    // Pack [wk(128) | wproj*scale(4, pad 32) | wq_b*qnw(512)] = 672 x 3072 BF16
    constexpr int kIdxRows = PN - PIK;  // 672
    constexpr float kDsaScale = 0.04419417382415922F;  // (128 * 4)^-0.5
    std::vector<u16> idx_bf16(static_cast<std::size_t>(kIdxRows) * D, 0);
    for (int r = 0; r < ID; ++r) {
      for (int c = 0; c < D; ++c) {
        idx_bf16[static_cast<std::size_t>(r) * D + c] =
            FloatToBf16Host(wk[static_cast<std::size_t>(r) * D + c]);
      }
    }
    for (int r = 0; r < IH; ++r) {
      for (int c = 0; c < D; ++c) {
        idx_bf16[static_cast<std::size_t>(ID + r) * D + c] = FloatToBf16Host(
            wproj[static_cast<std::size_t>(r) * D + c] * kDsaScale);
      }
    }
    for (int r = 0; r < IH * ID; ++r) {
      for (int c = 0; c < D; ++c) {
        idx_bf16[static_cast<std::size_t>(ID + 32 + r) * D + c] = FloatToBf16Host(
            wqb[static_cast<std::size_t>(r) * D + c] * qnw[c]);
      }
    }
    m.idx_proj = Upload<u16>(idx_bf16.data(), idx_bf16.size());
    return m;
  }

  GdpLayer LoadGdp(int layer_idx, const std::string& pfx) {
    GdpLayer g{};
    g.layer_index = layer_idx;
    g.q_proj = LoadLinear(pfx + "q_proj", D, GH * KD, true);
    g.k_proj = LoadLinear(pfx + "k_proj", D, GH * KD * HP, true);
    g.v_proj = LoadLinear(pfx + "v_proj", D, GH * VD * HP, true);
    g.o_gate_proj = LoadLinear(pfx + "o_gate_proj", D, GOUT, true);
    g.o_proj = LoadLinear(pfx + "o_proj", GOUT, D, true);

    const auto dec_h = ReadTensorBf16(*pack, pfx + "decay_proj.weight",
                                      static_cast<std::size_t>(GH) * D);
    const auto beta_h = ReadTensorBf16(*pack, pfx + "beta_proj.weight",
                                       static_cast<std::size_t>(GH * HP) * D);
    std::vector<u16> ctl(static_cast<std::size_t>(GCTL) * D);
    std::copy(dec_h.begin(), dec_h.end(), ctl.begin());
    std::copy(beta_h.begin(), beta_h.end(),
              ctl.begin() + static_cast<std::ptrdiff_t>(dec_h.size()));
    g.ctl_proj = Upload<u16>(ctl.data(), ctl.size());

    if (pack->Find(pfx + "conv1d.weight") != nullptr) {
      const auto cv =
          ReadTensorBf16(*pack, pfx + "conv1d.weight",
                         static_cast<std::size_t>(QKV) * 4);
      g.conv = Upload<u16>(cv.data(), cv.size());
    } else {
      std::vector<u16> cv(static_cast<std::size_t>(QKV) * 4);
      std::size_t off = 0;
      for (const auto& [nm, rows] :
           {std::pair{"q_conv1d.weight", GH * KD},
            {"k_conv1d.weight", GH * KD * HP},
            {"v_conv1d.weight", GH * VD * HP}}) {
        const auto part = ReadTensorBf16(
            *pack, pfx + nm, static_cast<std::size_t>(rows) * 4);
        std::copy(part.begin(), part.end(),
                  cv.begin() + static_cast<std::ptrdiff_t>(off));
        off += part.size();
      }
      g.conv = Upload<u16>(cv.data(), cv.size());
    }

    const auto alog = ReadTensorFloats(*pack, pfx + "A_log", GH);
    const auto dtb = ReadTensorFloats(*pack, pfx + "dt_bias", GH);
    const auto onm = ReadTensorBf16(*pack, pfx + "o_norm.weight", GOUT);
    g.a_log = Upload<float>(alog.data(), GH);
    g.dt_bias = Upload<float>(dtb.data(), GH);
    g.o_norm = Upload<u16>(onm.data(), GOUT);
    return g;
  }

  Read LoadRead(std::string_view norm_name, std::string_view logit_name) {
    const auto nw = ReadTensorBf16(*pack, norm_name, D);
    Read r{Upload<u16>(nw.data(), D), nullptr, {1.F, 0.F, 0.F}};
    if (!logit_name.empty()) {
      const auto v = ReadTensorFloats(*pack, logit_name, 3);
      for (int i = 0; i < 3; ++i)
        r.mix[i] = 1.F / (1.F + std::exp(-v[i]));
    }
    return r;
  }

  Write LoadWrite(const std::string& conn_prefix) {
    const std::string ret_key =
        pack->Find(conn_prefix + ".writer.retention_logit") != nullptr
            ? conn_prefix + ".writer.retention_logit"
            : conn_prefix + ".writer.discount.retention_logit";
    const auto keep = ReadTensorFloats(*pack, ret_key, 3);
    const auto gain =
        ReadTensorFloats(*pack, conn_prefix + ".writer.write_logit", 3);
    Write w{};
    for (int i = 0; i < 3; ++i) {
      w.keep[i] = 1.F - max_forget / (1.F + std::exp(keep[i]));
      w.gain[i] = 2.F / (1.F + std::exp(-gain[i]));
    }
    return w;
  }

  void LoadConfig() {
    const auto& tc = pack->TextConfig();
    if (const auto* v = tc.find("rms_norm_eps"); v && v->is_number())
      eps = static_cast<float>(v->as_double());
    if (const auto* v = tc.find("dsa_norm_eps"); v && v->is_number())
      indexer_eps = static_cast<float>(v->as_double());
    if (const auto* v = tc.find("moe_routed_scale"); v && v->is_number())
      routed_scale = static_cast<float>(v->as_double());
    if (tc.member_str("moe_router_bias_space") == "logit")
      router_logit_space = true;
    if (const auto* v = tc.find("wide_residual_max_forget"); v && v->is_number())
      max_forget = static_cast<float>(v->as_double());
    if (const auto* v = tc.find("gdp_decay_lower_bound");
        v != nullptr && v->is_number()) {
      has_decay_lb = true;
      decay_lb = static_cast<float>(v->as_double());
    }
  }

  void LoadModel(bool want_mtp) {
    LoadConfig();
    slab_active = true;
    slab_ptr = nullptr;
    slab_rem = 0;
    void* tmp_stage = nullptr;
    CheckHip(hipMalloc(&tmp_stage, kStagingBytes + 4096U), "staging_d");
    staging_d = static_cast<u16*>(tmp_stage);
    void* tmp_stage_h = nullptr;
    CheckHip(hipHostMalloc(&tmp_stage_h, kStagingBytes, 0), "staging_h");
    staging_h = static_cast<u8*>(tmp_stage_h);

    for (int i = 0; i < kNumBlocks; ++i) {
      const std::string l =
          "model.language_model.layers." + std::to_string(i) + ".";
      Block b{};
      b.layer_index = i;
      const bool is_gdp = pack->Find(l + "mixer.A_log") != nullptr;
      if (is_gdp) {
        b.gdp = static_cast<int>(gdp.size());
        gdp.push_back(LoadGdp(i, l + "mixer."));
      } else {
        b.mqa = static_cast<int>(mqa.size());
        mqa.push_back(LoadMqa(i, l + "mixer."));
      }
      b.attn = LoadWrite(l + "attention_connection");
      b.mix = LoadRead(l + "attention_norm.weight",
                       l + "attention_connection.reader.read_logit");
      b.mix.out = A;

      if (pack->Find(l + "ffn.router_biases") != nullptr) {
        b.ffn = LoadWrite(l + "ffn_connection");
        b.pre = LoadRead(l + "ffn_norm.weight",
                         l + "ffn_connection.reader.read_logit");
        b.pre.out = F;
        b.shortcut = LoadRead(l + "ffn.shortcut_moe_pre_norm.weight",
                              l + "ffn.shortcut_moe_reader.read_logit");
        b.shortcut.out = B;
        b.moe = static_cast<int>(moe.size());
        moe.push_back(LoadMoe(i, l + "ffn."));
      } else if (pack->Find(l + "ffn.w1.trellis") != nullptr ||
                 pack->Find(l + "ffn.w1.weight") != nullptr) {
        b.dense = true;
        b.ffn = LoadWrite(l + "ffn_connection");
        b.pre = LoadRead(l + "ffn_norm.weight",
                         l + "ffn_connection.reader.read_logit");
        b.pre.out = F;
        b.w1 = LoadLinear(l + "ffn.w1", D, 12288, true);
        b.w2 = LoadLinear(l + "ffn.w2", 12288, D, true);
      }
      blocks.push_back(std::move(b));
      if ((i & 7) == 7)
        pack->ReleasePageCache();
    }

    if (blocks.size() != kNumBlocks || gdp.size() != kNumGdp ||
        mqa.size() != kNumMqa) {
      throw std::runtime_error("nemochonk_exl3: unexpected 40-layer topology");
    }

    readout = LoadRead("model.language_model.norm.weight",
                       "model.language_model.wide_residual_readout.read_logit");
    head = LoadLinear("lm_head", D, VOCAB, false);

    const auto emb_h = ReadTensorBf16(
        *pack, "model.language_model.embed_tokens.weight",
        static_cast<std::size_t>(VOCAB) * D);
    embed = Upload<u16>(emb_h.data(), emb_h.size());

    if (want_mtp && pack->Find("mtp.pre_fc_norm_embedding.weight") != nullptr) {
      has_mtp_flag = true;
      const std::string ml = "mtp.layers.0.";
      mqa.push_back(LoadMqa(-1, ml + "mixer."));
      moe.push_back(LoadMoe(-1, ml + "ffn."));
      mtp_fc = LoadLinear("mtp.fc", 2 * D, D, true);
      const auto we_h =
          ReadTensorBf16(*pack, "mtp.pre_fc_norm_embedding.weight", D);
      const auto wh_h =
          ReadTensorBf16(*pack, "mtp.pre_fc_norm_hidden.weight", D);
      mtp_we = Upload<u16>(we_h.data(), D);
      mtp_wh = Upload<u16>(wh_h.data(), D);
      mtp_mix = LoadRead(ml + "attention_norm.weight", "");
      mtp_mix.out = A;
      mtp_shortcut = LoadRead(ml + "ffn.shortcut_moe_pre_norm.weight", "");
      mtp_shortcut.out = B;
      mtp_pre = LoadRead(ml + "ffn_norm.weight", "");
      mtp_pre.out = F;
      mtp_out = LoadRead("mtp.norm.weight", "");
      mtp_out.out = MH;
    }

    slab_active = false;
    (void)hipFree(staging_d);
    staging_d = nullptr;
    (void)hipHostFree(staging_h);
    staging_h = nullptr;
    pack->ReleasePageCache();
  }

  void BindReadOutputs() {
    for (auto& b : blocks) {
      b.mix.out = A;
      if (b.moe >= 0) {
        b.pre.out = F;
        b.shortcut.out = B;
      } else if (b.dense) {
        b.pre.out = F;
      }
    }
    if (has_mtp_flag) {
      mtp_mix.out = A;
      mtp_shortcut.out = B;
      mtp_pre.out = F;
      mtp_out.out = MH;
    }
  }

  void AllocateScratch() {
    const std::size_t C = static_cast<std::size_t>(chunk);
    const std::size_t pairs = C * TOPK;
    const std::size_t sub = std::min<std::size_t>(C, kAttnSub);

    exl_scratch.xh_elems = std::max<std::size_t>(C, 256) * 12288;
    exl_scratch.xh = Device<__half>(exl_scratch.xh_elems);
    exl_scratch.partial_elems = std::size_t{4} * 1024 * 1024;
    exl_scratch.partial = Device<float>(exl_scratch.partial_elems);
    exl_scratch.done_elems = std::size_t{64} * 1024;
    exl_scratch.done = Device<unsigned>(exl_scratch.done_elems);
    CheckHip(hipMemset(exl_scratch.done, 0,
                       exl_scratch.done_elems * sizeof(unsigned)),
             "memset done");

    S = Device<float>(C * 3 * D);
    A = Device<u16>(C * D);
    B = Device<u16>(C * D);
    F = Device<u16>(C * D);
    U0 = Device<u16>(C * D);
    U1 = Device<u16>(C * D);
    H = Device<u16>((C + 1) * D);
    MH = Device<u16>(C * D);
    G = Device<u16>(C * GIN);
    G32 = Device<float>(C * PN);
    O = Device<u16>(C * GOUT);
    W = Device<u16>(C * 12288);
    M = Device<u16>(C * 2 * D);
    AO = Device<float>(C * QH * HD);

    r_bf16 = Device<u16>(C * LAT);
    lat_f16 = Device<__half>(C * LAT);
    moe_mid_f16 = Device<__half>(pairs * EH);
    h_mid = Device<float>(static_cast<std::size_t>(MAXROWS) * TOPK * EH);
    y = Device<float>(pairs * LAT);
    wt = Device<float>(pairs);
    ids = Device<int>(pairs);
    d_toks = Device<int>(C + MAXROWS);

    moe_count = Device<int>(NE);
    moe_bounds = Device<int>(NE + 1);
    moe_cursor = Device<int>(NE);
    moe_xrows = Device<int>(pairs);
    moe_pair_ids = Device<int>(pairs);
    moe_rtiles = Device<int>(NE + pairs / 128 + 16);
    moe_ntiles = Device<int>(1);
    h_ntiles = Pinned<int>(1);

    qx = Device<u8>(C * 12288);
    qs = Device<float>(C * 12288 / 32);
    qi = Device<u8>(C * IH * ID);
    qw = Device<float>(C * IH);
    scores = Device<float>(sub * static_cast<std::size_t>(ctx));
    idx = Device<int>(sub * SEL);
    cnt = Device<int>(sub);
    probs = Device<float>(
        std::max(sub * SEL * QH,
                 static_cast<std::size_t>(MAXROWS) * MAX_SPLITS * PART));
    lora_tmp = Device<float>(C * 64);

    logits = Device<float>(static_cast<std::size_t>(MAXROWS) * VOCAB);
    host_logits = Pinned<float>(static_cast<std::size_t>(MAXROWS) * VOCAB);
    pid = Pinned<int>(C + MAXROWS);
    vid = Pinned<int>(MAXROWS + 2);
  }

  // ---- Lazy Q8 Prefill Cache & Unified Linear Dispatch ----
  void EnsureQ8(const AnyLinear& m) {
    if (m.has_q8 || !m.is_exl3)
      return;
    const std::size_t ggml_bytes = rocm::Exl3Q8Bytes(m.exl);
    if (q8_tmp == nullptr) {
      // Max dense matrix is 12288 x 3072 -> ~40 MiB temporary ggml Q8 buffer
      q8_tmp = DeviceQ8<u8>(std::size_t{12288} * (3072 / 32) * 34);
    }
    if (!rocm::Exl3DequantizeQ8(m.exl, 0, q8_tmp, q))
      throw std::runtime_error("nemochonk_exl3: Exl3DequantizeQ8 failed");
    const int stride = m.in + ROW_GAP;
    const std::size_t nw = static_cast<std::size_t>(m.out) * stride;
    const std::size_t ns =
        static_cast<std::size_t>((m.out + 31) / 32) * m.in;
    u8* w = DeviceQ8<u8>(nw);
    u16* sc = DeviceQ8<u16>(ns);
    CheckHip(hipMemsetAsync(w, 0, nw, q), "memset q8 w");
    CheckHip(hipMemsetAsync(sc, 0, ns * 2, q), "memset q8 sc");
    k::k_ggml_q8_to_lin<<<dim3((m.in / 32 + 7) / 8, m.out), 256, 0, q>>>(
        q8_tmp, w, sc, m.out, m.in, stride);
    (void)ggml_bytes;
    m.q8 = {w, sc, m.out, m.in, stride};
    m.has_q8 = true;
  }

  template<int F32_IN, int F32_OUT, int ACT>
  void RunBf16(const u16* w, int N, int K, const void* x, int xs, void* out,
               int os, int T) {
    if (!prefill_mode && T <= MAXROWS) {
      k::k_bf16_gemv<F32_IN, F32_OUT, ACT>
          <<<dim3((N + 7) / 8, T), 256, 0, q>>>(x, xs, w, N, K, out, os, T);
    } else {
      k::k_bf16_wmma<F32_IN, F32_OUT, ACT>
          <<<dim3((N + 63) / 64, (T + 31) / 32), 256, 0, q>>>(x, xs, w, N, K,
                                                              out, os, T);
    }
  }

  template<int F32_IN, int F32_OUT, int ACT>
  void RunAny(const AnyLinear& m, const void* x, int xs, void* out, int os,
              int T) {
    if (!m.is_exl3) {
      RunBf16<F32_IN, F32_OUT, ACT>(m.bf16, m.out, m.in, x, xs, out, os, T);
      return;
    }
    if (!prefill_mode && T <= MAXROWS) {
      rocm::Exl3LinearIO io{};
      if constexpr (!F32_IN)
        io.x_bf16 = static_cast<const u16*>(x);
      if constexpr (!F32_OUT)
        io.y_bf16 = static_cast<u16*>(out);
      if constexpr (ACT != 0)
        io.clamped_relu2_output = true;
      if (!rocm::Exl3Linear(m.exl,
                            F32_IN ? static_cast<const float*>(x) : nullptr,
                            static_cast<u32>(xs), 1, nullptr,
                            F32_OUT ? static_cast<float*>(out) : nullptr,
                            static_cast<u32>(os), static_cast<u32>(T),
                            exl_scratch, q, io)) {
        throw std::runtime_error("nemochonk_exl3: Exl3Linear failed");
      }
      return;
    }
    if (use_q8_cache && m.allow_q8_cache) {
      EnsureQ8(m);
      k::k_quant_act<F32_IN><<<T, 256, 0, q>>>(x, xs, m.in, qx, qs);
      k::k_gemm_q8<ACT>
          <<<dim3((m.out + k::GBM - 1) / k::GBM, (T + k::GBN - 1) / k::GBN),
             256, 0, q>>>(qx, qs, m.q8, out, os, F32_OUT, T);
      return;
    }
    rocm::Exl3GemmOut gout{};
    if constexpr (!F32_IN)
      gout.x_bf16 = static_cast<const u16*>(x);
    if constexpr (!F32_OUT)
      gout.y_bf16 = static_cast<u16*>(out);
    if constexpr (ACT != 0)
      gout.clamped_relu2_output = true;
    rocm::Exl3GemmRoute empty_route{};
    if (!rocm::Exl3LinearGemm(
            m.exl, F32_IN ? static_cast<const float*>(x) : nullptr,
            static_cast<u32>(xs), 1, nullptr, static_cast<u32>(T),
            F32_OUT ? static_cast<float*>(out) : nullptr, static_cast<u32>(os),
            static_cast<u32>(T), empty_route, exl_scratch, q, gout)) {
      throw std::runtime_error("nemochonk_exl3: Exl3LinearGemm failed");
    }
  }

  template<int F32_IN>
  void ApplyLoraIfActive(int layer_idx, LoraSiteKind kind, const void* x,
                         int xs, u16* y_bf16, int ys, int T) {
    if (layer_idx < 0 || active_session == nullptr ||
        active_session->lora.empty()) {
      return;
    }
    for (const auto& term : active_session->lora) {
      if (term.patch == nullptr || term.patch->layer != layer_idx ||
          term.patch->kind != kind || term.multiplier == 0.0F) {
        continue;
      }
      const auto& p = *term.patch;
      k::k_lora_down<F32_IN><<<dim3(p.rank, T), 256, 0, q>>>(
          x, xs, p.d_a, p.in_features, p.rank, lora_tmp);
      k::k_lora_up_add<<<dim3((p.out_features + 255) / 256, T), 256, 0, q>>>(
          lora_tmp, p.d_b, p.out_features, p.rank, term.multiplier, y_bf16, ys);
    }
  }

  // ---- Block Forward Passes ----
  void Residual(const u16* u0, const u16* u1, const Write& w, const Read& a,
                const Read& b, int T) {
    k::k_residual<<<T, 256, 0, q>>>(S, u0, u1, w, a, b, eps);
  }

  void RunGdp(const GdpLayer& g, Session& s, int idx_gdp, int T, int p0) {
    if (!prefill_mode && T <= MAXROWS && g.q_proj.is_exl3 && g.k_proj.is_exl3 &&
        g.v_proj.is_exl3 && g.o_gate_proj.is_exl3) {
      const auto uT = static_cast<u32>(T);
      const rocm::Exl3Job jobs[4] = {
          {g.q_proj.exl,
           nullptr,
           D,
           1,
           nullptr,
           nullptr,
           GIN,
           uT,
           {A, G, false, false}},
          {g.k_proj.exl,
           nullptr,
           D,
           1,
           nullptr,
           nullptr,
           GIN,
           uT,
           {A, G + GH * KD, false, false}},
          {g.v_proj.exl,
           nullptr,
           D,
           1,
           nullptr,
           nullptr,
           GIN,
           uT,
           {A, G + GH * KD * (1 + HP), false, false}},
          {g.o_gate_proj.exl,
           nullptr,
           D,
           1,
           nullptr,
           nullptr,
           GIN,
           uT,
           {A, G + QKV, false, false}},
      };
      if (!rocm::Exl3LinearGroup(jobs, 4, exl_scratch, q))
        throw std::runtime_error("nemochonk_exl3: GDP Exl3LinearGroup failed");
    } else {
      RunAny<0, 0, 0>(g.q_proj, A, D, G, GIN, T);
      RunAny<0, 0, 0>(g.k_proj, A, D, G + GH * KD, GIN, T);
      RunAny<0, 0, 0>(g.v_proj, A, D, G + GH * KD * (1 + HP), GIN, T);
      RunAny<0, 0, 0>(g.o_gate_proj, A, D, G + QKV, GIN, T);
    }
    RunBf16<0, 0, 0>(g.ctl_proj, GCTL, D, A, D, G + QKV + GOUT, GIN, T);

    k::k_gdp<<<GH, 256, 0, q>>>(
        G, g.conv,
        s.ring + static_cast<std::size_t>(idx_gdp) * RING * QKV,
        s.gdp + static_cast<std::size_t>(idx_gdp) * SLOTS * GH * VD * KD,
        g.a_log, g.dt_bias, g.o_norm, O, p0, T, eps, has_decay_lb, decay_lb);

    RunAny<0, 0, 0>(g.o_proj, O, GOUT, U0, D, T);
    ApplyLoraIfActive<0>(g.layer_index, LoraSiteKind::kMixerOut, O, GOUT, U0, D,
                         T);
  }

  void StoreKeys(const MqaLayer& a, u16* kv, u8* ik, float* is, int T, int p0,
                 bool queries) {
    k::k_mqa_store<<<T, 256, 0, q>>>(G32, A, a.kw, a.kb, a.c1, a.c2, kv, ik, is,
                                     qi, qw, p0, queries, indexer_eps);
  }

  void RunMqa(const MqaLayer& a, u16* kv, u8* ik, float* is, int T, int p0) {
    const bool select = p0 + T > SEL;
    if (!prefill_mode && T <= MAXROWS && a.q_proj.is_exl3 && a.k_proj.is_exl3 &&
        a.v_proj.is_exl3) {
      const auto uT = static_cast<u32>(T);
      const rocm::Exl3Job jobs[3] = {
          {a.q_proj.exl, nullptr, D, 1, nullptr, G32, PN, uT, {A, nullptr, false, false}},
          {a.k_proj.exl,
           nullptr,
           D,
           1,
           nullptr,
           G32 + PK,
           PN,
           uT,
           {A, nullptr, false, false}},
          {a.v_proj.exl,
           nullptr,
           D,
           1,
           nullptr,
           G32 + PV,
           PN,
           uT,
           {A, nullptr, false, false}},
      };
      if (!rocm::Exl3LinearGroup(jobs, 3, exl_scratch, q))
        throw std::runtime_error("nemochonk_exl3: MQA Exl3LinearGroup failed");
    } else {
      RunAny<0, 1, 0>(a.q_proj, A, D, G32, PN, T);
      RunAny<0, 1, 0>(a.k_proj, A, D, G32 + PK, PN, T);
      RunAny<0, 1, 0>(a.v_proj, A, D, G32 + PV, PN, T);
    }
    const int idx_rows = select ? (PN - PIK) : ID;  // 672 with queries, else 128
    RunBf16<0, 1, 0>(a.idx_proj, idx_rows, D, A, D, G32 + PIK, PN, T);

    StoreKeys(a, kv, ik, is, T, p0, select);
    for (int o = 0; o < T; o += kAttnSub) {
      const int n = std::min(kAttnSub, T - o), p = p0 + o, keys = p + n;
      if (select) {
        k::k_mqa_score<<<dim3((keys + kScoreKeys - 1) / kScoreKeys, (n + 3) / 4),
                         256, 0, q>>>(ik, is,
                                      qi + static_cast<k::i64>(o) * IH * ID,
                                      qw + o * IH, scores, keys, p, n);
        k::k_mqa_pick<<<n, PICK, 0, q>>>(scores, keys, p, idx, cnt);
      }
      if (!prefill_mode && n <= MAXROWS) {
        k::k_mqa_part<<<dim3((std::min(SEL, keys) + SPLIT - 1) / SPLIT, n), 256,
                        0, q>>>(G32 + static_cast<k::i64>(o) * PN, kv,
                                select ? idx : nullptr, select ? cnt : nullptr,
                                p, probs);
        k::k_mqa_merge<<<n, 256, 0, q>>>(probs, select ? cnt : nullptr, p,
                                         AO + static_cast<k::i64>(o) * QH * HD);
      } else {
        k::k_mqa_attend<<<n, 256, 0, q>>>(
            G32 + static_cast<k::i64>(o) * PN, kv, select ? idx : nullptr,
            select ? cnt : nullptr, p, probs,
            AO + static_cast<k::i64>(o) * QH * HD);
      }
    }
    RunAny<1, 0, 0>(a.o_proj, AO, QH * HD, U0, D, T);
    ApplyLoraIfActive<1>(a.layer_index, LoraSiteKind::kMixerOut, AO, QH * HD,
                         U0, D, T);
  }

  void RunMoe(const MoeLayer& m, int T) {
    const int pairs = T * TOPK;
    // Router gate [T, 512] F32 + down_proj [T, 768] BF16 (reuse r_bf16 as input z_in)
    RunAny<0, 1, 0>(m.gate, B, D, G32, NE, T);
    k::k_route<<<T, 256, 0, q>>>(G32, NE, m.bias, router_logit_space,
                                 routed_scale, ids, wt);
    RunAny<0, 0, 0>(m.down, B, D, r_bf16, LAT, T);

    if (!prefill_mode && T <= MAXROWS) {
      rocm::Exl3LinearIO io1{};
      io1.x_bf16 = r_bf16;
      io1.clamped_relu2_output = true;
      if (!rocm::Exl3Linear(m.e1, nullptr, LAT, TOPK, ids, h_mid, EH,
                            static_cast<u32>(pairs), exl_scratch, q, io1)) {
        throw std::runtime_error("nemochonk_exl3: expert w1 Exl3Linear failed");
      }
      if (!rocm::Exl3Linear(m.e2, h_mid, EH, 1, ids, y, LAT,
                            static_cast<u32>(pairs), exl_scratch, q)) {
        throw std::runtime_error("nemochonk_exl3: expert w2 Exl3Linear failed");
      }
    } else {
      const k::i64 n_lat = static_cast<k::i64>(T) * LAT;
      k::k_bf16_to_f16<<<(n_lat + 255) / 256, 256, 0, q>>>(r_bf16, lat_f16,
                                                           n_lat);
      CheckHip(hipMemsetAsync(moe_count, 0, NE * sizeof(int), q),
               "memset moe_count");
      k::k_moe_count<<<(pairs + 255) / 256, 256, 0, q>>>(ids, pairs, moe_count);
      k::k_moe_plan<<<1, 32, 0, q>>>(moe_count, moe_bounds, moe_cursor,
                                     moe_rtiles, moe_ntiles);
      k::k_moe_place<<<(pairs + 255) / 256, 256, 0, q>>>(
          ids, pairs, moe_cursor, moe_xrows, moe_pair_ids);
      CheckHip(hipMemcpyAsync(h_ntiles, moe_ntiles, sizeof(int),
                              hipMemcpyDeviceToHost, q),
               "copy ntiles");
      Sync();
      const auto n_tiles = static_cast<u32>(*h_ntiles);

      rocm::Exl3GemmRoute r1{moe_rtiles, n_tiles, moe_bounds, moe_xrows,
                             nullptr};
      rocm::Exl3GemmOut out1{};
      out1.x_half = lat_f16;
      out1.y_half = moe_mid_f16;
      out1.fused_input = true;
      out1.clamped_relu2_output = true;
      if (!rocm::Exl3LinearGemm(m.e1, nullptr, LAT, 1, nullptr,
                                static_cast<u32>(pairs), nullptr, EH,
                                static_cast<u32>(pairs), r1, exl_scratch, q,
                                out1)) {
        throw std::runtime_error(
            "nemochonk_exl3: expert w1 Exl3LinearGemm failed");
      }

      rocm::Exl3GemmRoute r2{moe_rtiles, n_tiles, moe_bounds, nullptr,
                             moe_pair_ids};
      rocm::Exl3GemmOut out2{};
      out2.x_half = moe_mid_f16;
      out2.fused_input = true;
      if (!rocm::Exl3LinearGemm(m.e2, nullptr, EH, 1, nullptr,
                                static_cast<u32>(pairs), y, LAT,
                                static_cast<u32>(pairs), r2, exl_scratch, q,
                                out2)) {
        throw std::runtime_error(
            "nemochonk_exl3: expert w2 Exl3LinearGemm failed");
      }
    }

    k::k_expert_sum_norm<<<T, 256, 0, q>>>(y, wt, m.routed_norm, r_bf16, eps);
    RunAny<0, 0, 0>(m.up, r_bf16, LAT, U0, D, T);
    ApplyLoraIfActive<0>(m.layer_index, LoraSiteKind::kRoutedUp, r_bf16, LAT,
                         U0, D, T);

    RunAny<0, 0, 1>(m.sh_w1, F, D, W, EH, T);
    RunAny<0, 0, 0>(m.sh_w2, W, EH, U1, D, T);
    ApplyLoraIfActive<0>(m.layer_index, LoraSiteKind::kSharedW2, W, EH, U1, D,
                         T);
  }

  bool RunBackbone(Session& s, const int* host_tokens, int T, int p0,
                   std::span<const InputRows> vision_rows, u16* hidden,
                   const std::function<bool()>& cancelled) {
    active_session = &s;
    const Read none{};
    const Write keep{};
    readout.out = hidden;

    CheckHip(hipMemcpyAsync(d_toks, host_tokens, T * sizeof(int),
                            hipMemcpyHostToDevice, q),
             "upload tokens");
    k::k_embed<<<T, 256, 0, q>>>(embed, d_toks, S);
    for (const auto& span : vision_rows) {
      const std::size_t p_beg = static_cast<std::size_t>(p0);
      const std::size_t p_end = p_beg + static_cast<std::size_t>(T);
      const std::size_t s_beg = std::max(span.first, p_beg);
      const std::size_t s_end = std::min(span.first + span.count, p_end);
      if (s_beg < s_end) {
        const float* src = span.device_rows + (s_beg - span.first) * D;
        k::k_inject_vision_span<<<static_cast<unsigned>(s_end - s_beg), 256, 0,
                                  q>>>(src, S, static_cast<int>(s_beg - p_beg));
      }
    }
    Residual(nullptr, nullptr, keep, blocks[0].mix, blocks[0].shortcut, T);

    for (std::size_t i = 0; i < blocks.size(); ++i) {
      if (cancelled && (i % 5 == 0)) {
        Sync();
        if (cancelled()) {
          active_session = nullptr;
          return false;
        }
      }
      const Block& b = blocks[i];
      const Read& a = i + 1 < blocks.size() ? blocks[i + 1].mix : readout;
      const Read& c = i + 1 < blocks.size() ? blocks[i + 1].shortcut : none;
      if (b.gdp >= 0)
        RunGdp(gdp[b.gdp], s, b.gdp, T, p0);
      else
        RunMqa(mqa[b.mqa], s.kv[b.mqa], s.ik[b.mqa], s.is[b.mqa], T, p0);

      if (!b.dense && b.moe < 0) {
        Residual(U0, nullptr, b.attn, a, c, T);
        continue;
      }
      Residual(U0, nullptr, b.attn, b.pre, none, T);
      if (b.dense) {
        RunAny<0, 0, 1>(b.w1, F, D, W, 12288, T);
        RunAny<0, 0, 0>(b.w2, W, 12288, U0, D, T);
        ApplyLoraIfActive<0>(b.layer_index, LoraSiteKind::kDenseW2, W, 12288,
                             U0, D, T);
        Residual(U0, nullptr, b.ffn, a, c, T);
      } else {
        RunMoe(moe[b.moe], T);
        Residual(U0, U1, b.ffn, a, c, T);
      }
    }
    active_session = nullptr;
    return true;
  }

  void Drafter(Session& s, const int* host_tokens, int n, int first,
               const u16* h, int* draft_host_out) {
    if (!has_mtp_flag)
      return;
    active_session = &s;
    const MqaLayer& a = mqa[kNumMqa];
    const Read none{};
    const Write set{{0, 0, 0}, {1, 0, 0}};
    const Write add{{1, 1, 1}, {1, 0, 0}};
    u16* kv = s.kv[kNumMqa] + 2 * HD;
    u8* ik = s.ik[kNumMqa] + ID;
    float* is = s.is[kNumMqa] + 1;
    const int p0 = first - 1;

    CheckHip(hipMemcpyAsync(d_toks, host_tokens, n * sizeof(int),
                            hipMemcpyHostToDevice, q),
             "upload mtp tokens");
    k::k_mtp_in<<<n, 256, 0, q>>>(embed, d_toks, h, mtp_we, mtp_wh, M, eps);
    RunAny<0, 0, 0>(mtp_fc, M, 2 * D, U0, D, n);
    k::k_residual<<<n, 256, 0, q>>>(S, U0, nullptr, set, mtp_mix, mtp_shortcut,
                                    eps);

    if (draft_host_out == nullptr) {
      // Populate MTP K, V, and indexer key only (skip Q, O, and MTP MoE!)
      RunAny<0, 1, 0>(a.k_proj, A, D, G32 + PK, PN, n);
      RunAny<0, 1, 0>(a.v_proj, A, D, G32 + PV, PN, n);
      RunBf16<0, 1, 0>(a.idx_proj, ID, D, A, D, G32 + PIK, PN, n);
      StoreKeys(a, kv, ik, is, n, p0, false);
      active_session = nullptr;
      return;
    }

    RunMqa(a, kv, ik, is, n, p0);
    Residual(U0, nullptr, add, mtp_pre, none, n);
    RunMoe(moe.back(), n);
    Residual(U0, U1, add, mtp_out, none, n);

    RunAny<0, 1, 0>(head, MH + static_cast<k::i64>(n - 1) * D, D, logits, VOCAB,
                    1);
    k::k_argmax<<<1, 256, 0, q>>>(logits, moe_ntiles);
    CheckHip(hipMemcpyAsync(h_ntiles, moe_ntiles, sizeof(int),
                            hipMemcpyDeviceToHost, q),
             "copy draft argmax");
    Sync();
    *draft_host_out = *h_ntiles;
    active_session = nullptr;
  }

  void Head(const u16* hidden, int n, Logits* out) {
    RunAny<0, 1, 0>(head, hidden, D, logits, VOCAB, n);
    CheckHip(
        hipMemcpyAsync(host_logits, logits,
                       static_cast<std::size_t>(n) * VOCAB * sizeof(float),
                       hipMemcpyDeviceToHost, q),
        "copy logits");
    Sync();
    if (out != nullptr) {
      out->assign(host_logits,
                  host_logits + static_cast<std::size_t>(n) * VOCAB);
    }
  }

  const u16* HiddenAt(const Session& s, int p) const {
    return s.hid + static_cast<k::i64>(p - s.hid_base) * D;
  }
};

Engine::Engine(std::shared_ptr<const Pack> pack, const EngineOptions& options)
    : impl_(std::make_unique<Impl>()) {
  auto& m = *impl_;
  m.pack = std::move(pack);
  m.ctx = (std::max(options.context, 512) + kScoreKeys - 1) / kScoreKeys *
          kScoreKeys;
  int req_chunk = options.chunk;
  if (QueryEffectiveHeadroomBytes() < kTightPoolBytes)
    req_chunk = std::min(req_chunk, 512);
  m.chunk = std::max(req_chunk, MAXROWS + 1);
  CheckHip(hipStreamCreate(&m.q), "hipStreamCreate");
  m.LoadModel(options.load_mtp);
  m.weight_device_bytes = m.total_device_bytes;
  m.AllocateScratch();
  m.BindReadOutputs();

  if (options.dense_prefill_cache == DensePrefillCacheMode::kOn) {
    m.use_q8_cache = true;
  } else if (options.dense_prefill_cache == DensePrefillCacheMode::kOff) {
    m.use_q8_cache = false;
  } else {
    m.use_q8_cache = QueryEffectiveHeadroomBytes() >= kAutoDenseCacheHeadroom;
  }
}

Engine::~Engine() {
  auto& m = *impl_;
  if (m.q != nullptr) {
    (void)hipStreamSynchronize(m.q);
    (void)hipStreamDestroy(m.q);
  }
  ReleaseOptionalCaches();
  for (void* p : m.device_allocs)
    (void)hipFree(p);
  for (void* p : m.pinned_allocs)
    (void)hipHostFree(p);
}

void Engine::ReleaseOptionalCaches() {
  auto& m = *impl_;
  if (m.q8_allocs.empty())
    return;
  if (m.q != nullptr)
    (void)hipStreamSynchronize(m.q);
  for (auto& g : m.gdp) {
    g.q_proj.has_q8 = g.k_proj.has_q8 = g.v_proj.has_q8 =
        g.o_gate_proj.has_q8 = g.o_proj.has_q8 = false;
  }
  for (auto& a : m.mqa) {
    a.q_proj.has_q8 = a.k_proj.has_q8 = a.v_proj.has_q8 = a.o_proj.has_q8 =
        false;
  }
  for (auto& mo : m.moe) {
    mo.down.has_q8 = mo.up.has_q8 = mo.sh_w1.has_q8 = mo.sh_w2.has_q8 = false;
  }
  for (auto& b : m.blocks) {
    b.w1.has_q8 = b.w2.has_q8 = false;
  }
  m.mtp_fc.has_q8 = false;
  for (void* p : m.q8_allocs)
    (void)hipFree(p);
  m.q8_allocs.clear();
  m.q8_tmp = nullptr;
  m.q8_cache_bytes = 0;
}

const Pack& Engine::pack() const noexcept { return *impl_->pack; }
int Engine::context() const noexcept { return impl_->ctx; }
int Engine::chunk() const noexcept { return impl_->chunk; }
int Engine::vocab() const noexcept { return VOCAB; }
bool Engine::has_mtp() const noexcept { return impl_->has_mtp_flag; }
bool Engine::dense_prefill_cache_enabled() const noexcept {
  return impl_->use_q8_cache;
}
std::size_t Engine::weight_bytes() const noexcept {
  return impl_->weight_device_bytes + impl_->q8_cache_bytes;
}
std::size_t Engine::scratch_bytes() const noexcept {
  return impl_->total_device_bytes - impl_->weight_device_bytes;
}
std::size_t Engine::session_bytes() const noexcept {
  const std::size_t mqa_layers = impl_->has_mtp_flag ? (kNumMqa + 1) : kNumMqa;
  return static_cast<std::size_t>(impl_->ctx + 1) * (2 * HD * 2 + ID + 4) *
             mqa_layers +
         kNumGdp * SLOTS * kGdpStateBytes + kRingBytes +
         static_cast<std::size_t>(MAXROWS) * D * 2;
}
int Engine::mixer_in_features(int layer) const {
  return impl_->blocks.at(static_cast<std::size_t>(layer)).gdp >= 0 ? GOUT
                                                                    : (QH * HD);
}
bool Engine::layer_has_moe(int layer) const {
  return impl_->blocks.at(static_cast<std::size_t>(layer)).moe >= 0;
}
bool Engine::layer_has_dense(int layer) const {
  return impl_->blocks.at(static_cast<std::size_t>(layer)).dense;
}

Session* Engine::Create() {
  auto s = std::make_unique<Session>();
  const auto alloc = [](auto*& p, std::size_t n) {
    void* v = nullptr;
    CheckHip(hipMalloc(&v, n * sizeof(*p)), "session hipMalloc");
    p = static_cast<std::remove_reference_t<decltype(p)>>(v);
  };
  const std::size_t rows = static_cast<std::size_t>(impl_->ctx + 1);
  const int max_mqa = impl_->has_mtp_flag ? kNumMqa : (kNumMqa - 1);
  for (int i = 0; i <= max_mqa; ++i) {
    alloc(s->kv[i], rows * 2 * HD);
    alloc(s->ik[i], rows * ID);
    alloc(s->is[i], rows);
  }
  alloc(s->gdp, kNumGdp * SLOTS * kGdpStateBytes / 4);
  alloc(s->ring, kRingBytes / 2);
  alloc(s->hid, static_cast<std::size_t>(MAXROWS) * D);
  return s.release();
}

void Engine::Destroy(Session* s) {
  if (s == nullptr)
    return;
  (void)hipStreamSynchronize(impl_->q);
  const int max_mqa = impl_->has_mtp_flag ? kNumMqa : (kNumMqa - 1);
  for (int i = 0; i <= max_mqa; ++i) {
    (void)hipFree(s->kv[i]);
    (void)hipFree(s->ik[i]);
    (void)hipFree(s->is[i]);
  }
  (void)hipFree(s->gdp);
  (void)hipFree(s->ring);
  (void)hipFree(s->hid);
  delete s;
}

void Engine::Reset(Session* s) const {
  s->pos = s->hid_base = s->mtp_pos = 0;
  s->tail.clear();
  s->drafted.clear();
}

int Engine::Position(const Session* s) const { return s->pos; }

void Engine::SetSessionLora(Session* s,
                            std::vector<ActiveLoraTerm> terms) const {
  s->lora = std::move(terms);
}

bool Engine::Append(Session* s, std::span<const std::int32_t> tokens,
                    std::span<const InputRows> vision_rows, Logits* logits,
                    const std::function<bool()>& cancelled,
                    const std::function<void(int, const float*)>& each,
                    bool prefill) {
  auto& m = *impl_;
  const int T = static_cast<int>(tokens.size());
  const int P = s->pos;
  if (T < 1 || T > m.chunk || P + T > m.ctx)
    throw std::invalid_argument("nemochonk_exl3: bad token count");

  struct PrefillScope {
    bool& flag;
    bool prev;
    explicit PrefillScope(bool& f, bool v) : flag(f), prev(f) { flag = v; }
    ~PrefillScope() { flag = prev; }
  };

  int* ids = m.pid + s->tail.size();
  std::copy(s->tail.begin(), s->tail.end(), m.pid);
  std::copy(tokens.begin(), tokens.end(), ids);

  {
    PrefillScope scope(m.prefill_mode, prefill);
    if (m.has_mtp_flag && !s->tail.empty()) {
      m.Drafter(*s, m.pid, static_cast<int>(s->tail.size()), s->mtp_pos,
                m.HiddenAt(*s, s->mtp_pos - 1), nullptr);
    }
    if (P > 0) {
      CheckHip(hipMemcpyDtoDAsync(m.H, const_cast<u16*>(m.HiddenAt(*s, P - 1)),
                                  D * 2, m.q),
               "copy prev hid");
    }
    if (!m.RunBackbone(*s, ids, T, P, vision_rows, m.H + D, cancelled))
      return false;

    if (m.has_mtp_flag) {
      const int first = std::max(P, 1);
      const int n = P + T - first;
      if (n > 0) {
        m.Drafter(*s, ids + (first - P), n, first,
                  m.H + static_cast<k::i64>(first - P) * D, nullptr);
      }
    }
  }
  CheckHip(hipMemcpyDtoDAsync(s->hid, m.H + static_cast<k::i64>(T) * D, D * 2,
                              m.q),
           "save last hid");
  s->pos = s->mtp_pos = P + T;
  s->hid_base = P + T - 1;
  s->tail.clear();

  if (each) {
    for (int i = 0; i < T; i += MAXROWS) {
      const int k = std::min(MAXROWS, T - i);
      m.Head(m.H + static_cast<k::i64>(i + 1) * D, k, nullptr);
      for (int j = 0; j < k; ++j)
        each(i + j, m.host_logits + static_cast<std::size_t>(j) * VOCAB);
    }
  }
  if (logits != nullptr)
    m.Head(m.H + static_cast<k::i64>(T) * D, 1, logits);
  else
    m.Sync();
  return true;
}

std::vector<std::int32_t> Engine::Verify(Session* s, std::int32_t pending,
                                         int drafts, Logits* logits) {
  auto& m = *impl_;
  const int P = s->pos;
  if (!m.has_mtp_flag || P < 1 || drafts < 1 || drafts > kMaxDrafts ||
      P + 1 + drafts > m.ctx) {
    throw std::invalid_argument("nemochonk_exl3: bad draft count");
  }
  std::copy(s->tail.begin(), s->tail.end(), m.pid);
  m.pid[s->tail.size()] = pending;
  m.vid[0] = pending;
  const int n = static_cast<int>(s->tail.size()) + 1;
  m.Drafter(*s, m.pid, n, s->mtp_pos, m.HiddenAt(*s, s->mtp_pos - 1),
            m.vid + 1);
  for (int i = 2; i <= drafts; ++i) {
    m.Drafter(*s, m.vid + i - 1, 1, P + i - 1,
              m.MH + (i == 2 ? static_cast<k::i64>(n - 1) * D : 0), m.vid + i);
  }
  (void)m.RunBackbone(*s, m.vid, drafts + 1, P, {}, s->hid, {});
  s->hid_base = P;
  m.Head(s->hid, drafts + 1, logits);
  s->drafted.assign(m.vid + 1, m.vid + 1 + drafts);
  return s->drafted;
}

void Engine::Commit(Session* s, int accepted) {
  auto& m = *impl_;
  if (m.has_mtp_flag && accepted > 0) {
    m.Drafter(*s, s->drafted.data(), accepted, s->pos + 1, s->hid, nullptr);
  }
  if (accepted > 0) {
    CheckHip(hipMemcpyDtoDAsync(s->hid,
                                s->hid + static_cast<k::i64>(accepted) * D,
                                D * 2, m.q),
             "commit last hid");
    m.Sync();
  }
  s->pos += 1 + accepted;
  s->mtp_pos = s->pos;
  s->hid_base = s->pos - 1;
  s->tail.clear();
  s->drafted.clear();
}

std::vector<Memory> Engine::Rows(Session* s) const {
  std::vector<Memory> v;
  const int max_mqa = impl_->has_mtp_flag ? kNumMqa : (kNumMqa - 1);
  for (int i = 0; i <= max_mqa; ++i) {
    v.push_back({s->kv[i], 2 * HD * 2});
    v.push_back({s->ik[i], ID});
    v.push_back({s->is[i], 4});
  }
  return v;
}

std::vector<Memory> Engine::StateAt(Session* s, int p) const {
  std::vector<Memory> v;
  for (int i = 0; i < kNumGdp; ++i) {
    v.push_back({reinterpret_cast<std::byte*>(s->gdp) +
                     (static_cast<std::size_t>(i) * SLOTS + p % SLOTS) *
                         kGdpStateBytes,
                 kGdpStateBytes});
  }
  v.push_back({s->ring, kRingBytes});
  v.push_back({s->hid + static_cast<k::i64>(s->pos == p ? p - 1 - s->hid_base : 0) * D,
               D * 2});
  return v;
}

void Engine::Restore(Session* s, int p) const {
  s->pos = s->mtp_pos = p;
  s->hid_base = p - 1;
  s->tail.clear();
  s->drafted.clear();
}

}  // namespace gufo::ext::nemochonk_exl3
