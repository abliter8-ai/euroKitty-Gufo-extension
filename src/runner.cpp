#include "runner.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <gufo/ext/adapter.hpp>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/sha256.hpp>
#include <gufo/ext/transfer_pool.hpp>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine.hpp"
#include "exl3/format.hpp"
#include "exl3/pack.hpp"
#include "text/chat_template.hpp"
#include "text/gufo_adapter.hpp"
#include "text/tokenizer.hpp"
#include "text/tool_dialect.hpp"
#include "vision/vision_cache.hpp"
#include "vision/vision_encoder.hpp"
#include "vision/vision_image.hpp"

namespace gufo::ext::nemochonk_exl3 {
namespace {

namespace nt = text;
namespace ga = text::gufo_adapter;
namespace dl = text::dialect;
namespace v = vision;

using cache::Rows;
using cache::TransferResult;

constexpr std::string_view kDefaultModelId = "nemochonk-exl3";
constexpr std::string_view kStateAbi = "nemochonk-exl3-state-v1";
constexpr std::uint32_t kDefaultContext = 32768;
constexpr int kChunk = 2048;

constexpr Rows kChunkRows = 256;
constexpr cache::ComponentId kRowsId{1}, kStateId{2}, kLogitsId{3};
constexpr std::size_t kBackingPage = 65536, kBackingBlockMetadata = 1024,
                      kBackingHeader = 4096, kBackingReserve = 4ULL << 20;
constexpr std::size_t kBatchTransferStreams = 16;
constexpr std::size_t kRamCacheBytes = std::size_t{4} << 30;

void CheckHip(hipError_t rc, const char* what = "hip") {
  if (rc != hipSuccess) {
    (void)hipGetLastError();
    throw std::runtime_error(std::string("nemochonk_exl3: ") + what + ": " +
                             hipGetErrorString(rc));
  }
}

void Log(std::string_view message) {
  std::fprintf(stderr, "nemochonk_exl3: %.*s\n",
               static_cast<int>(message.size()), message.data());
}

float Bf16BitsToFloat(std::uint16_t b) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16);
}

using Coverage = std::vector<std::pair<std::size_t, std::size_t>>;
bool Covered(Coverage ranges, std::size_t end) {
  std::ranges::sort(ranges);
  std::size_t frontier = 0;
  for (const auto& [first, last] : ranges) {
    if (first > frontier)
      return false;
    frontier = std::max(frontier, last);
  }
  return frontier == end;
}

// ---- Rank-R PEFT LoRA Handle & Capability ----
struct LoraDeviceHandle final : TextLoraHandle {
  float alpha{1.0F};
  std::vector<LoraSitePatch> patches;
  std::vector<void*> device_buffers;
  std::size_t device_bytes{0};

  ~LoraDeviceHandle() override {
    for (void* p : device_buffers)
      (void)hipFree(p);
  }
};

struct ImageEntry {
  std::shared_ptr<const v::DecodedImage> image;
  std::size_t first{0};
  std::mutex mutex;
  std::shared_ptr<const v::ImageRows> rows;
  [[nodiscard]] std::size_t tokens() const { return image->grid.tokens(); }
};

struct ImageTokenIds {
  TextRunnerToken img{0}, brk{0}, end{0};
};

bool ImageAt(std::span<const TextRunnerToken> tokens, std::size_t at,
             const v::ImageGrid& grid, const ImageTokenIds& ids) {
  const auto cols = static_cast<std::size_t>(grid.cols);
  if (at + grid.tokens() > tokens.size())
    return false;
  for (int r = 0; r < grid.rows; ++r) {
    const auto row = tokens.subspan(at + r * (cols + 1), cols + 1);
    for (std::size_t c = 0; c < cols; ++c)
      if (row[c] != ids.img)
        return false;
    if (row[cols] != (r + 1 == grid.rows ? ids.end : ids.brk))
      return false;
  }
  return true;
}

struct PromptContext final : TextPromptContext {
  std::vector<std::unique_ptr<ImageEntry>> images;
  std::string vision_identity;
  ImageTokenIds ids;

  [[nodiscard]] bool TokenizationIndependent() const override {
    return images.empty();
  }

  [[nodiscard]] std::size_t PrefillStop(std::size_t position,
                                        bool up) const override {
    for (const auto& e : images) {
      const std::size_t beg = e->first;
      const std::size_t end = beg + e->tokens();
      if (position > beg && position < end)
        return up ? end : beg;
    }
    return position;
  }

  void IdentifyImages() {
    cache_prefixes.clear();
    crypto::Sha256Hasher running;
    const auto feed = [&](const void* p, std::size_t n) {
      running.Update({static_cast<const std::uint8_t*>(p), n});
    };
    feed(vision_identity.data(), vision_identity.size());
    for (const auto& e : images) {
      const auto before = running.Digest();
      cache_prefixes.push_back(
          {e->first, e == images.front() ? std::vector<std::uint8_t>{}
                                         : std::vector<std::uint8_t>(
                                               before.begin(), before.end())});
      const std::uint64_t pos[3] = {
          e->first, static_cast<std::uint64_t>(e->image->grid.cols),
          static_cast<std::uint64_t>(e->image->grid.rows)};
      feed(pos, sizeof pos);
      feed(e->image->digest.data(), e->image->digest.size());
    }
    const auto full = running.Finish();
    cache_identity.assign(full.begin(), full.end());
  }

  [[nodiscard]] std::shared_ptr<const TextPromptContext> Realigned(
      std::span<const TextRunnerToken> aligned, std::size_t common,
      std::size_t seam, std::size_t aligned_seam) const override {
    auto out = std::make_shared<PromptContext>();
    out->vision_identity = vision_identity;
    out->ids = ids;
    std::size_t from = common;
    for (const auto& e : images) {
      auto moved = std::make_unique<ImageEntry>();
      moved->image = e->image;
      const std::size_t n = e->tokens();
      if (e->first + n <= common) {
        moved->first = e->first;
      } else if (e->first >= seam) {
        moved->first = e->first - seam + aligned_seam;
      } else if (e->first >= common && e->first + n <= seam) {
        const auto head = aligned.first(std::min(aligned_seam, aligned.size()));
        std::size_t at = from;
        while (at + n <= head.size() && !ImageAt(head, at, e->image->grid, ids))
          ++at;
        if (at + n > head.size())
          return nullptr;
        moved->first = at;
        from = at + n;
      } else {
        return nullptr;
      }
      {
        const std::lock_guard lock(e->mutex);
        moved->rows = e->rows;
      }
      out->images.push_back(std::move(moved));
    }
    if (!out->images.empty())
      out->IdentifyImages();
    return out;
  }
};

class Adapter;

class Slot final : public cache::Slot {
public:
  Slot(Adapter& adapter, cache::MutationGuard& guard);
  ~Slot() override;
  bool IsValid() const noexcept override { return !restoring && !failed; }

  struct Job {
    Slot* owner;
    bool load;
    std::optional<cache::Completion> completion;
    std::optional<TransferResult> result;
    mutable std::mutex mutex;
    bool Settled() const noexcept {
      const std::lock_guard lock(mutex);
      return result.has_value();
    }
    bool Ready() const noexcept {
      const std::lock_guard lock(mutex);
      return result || completion->Ready();
    }
    TransferResult Wait() noexcept {
      const std::lock_guard lock(mutex);
      if (!result) {
        result = completion->Wait();
        completion.reset();
        if (load && *result == TransferResult::kFailed)
          owner->failed = true;
        --owner->pending;
      }
      return *result;
    }
  };
  class Signal final : public cache::CompletionSignal {
  public:
    explicit Signal(std::shared_ptr<Job> job) : job_(std::move(job)) {}
    bool Ready() const noexcept override { return job_->Ready(); }
    TransferResult Wait() noexcept override { return job_->Wait(); }

  private:
    std::shared_ptr<Job> job_;
  };

  void BeforeWrite(Rows first, Rows end) {
    if (restoring || failed || pending)
      throw std::logic_error("NemoChonk EXL3 slot is not ready for mutation");
    if (first < end)
      guard.BeforeOverwrite(kRowsId, first, end);
  }
  void BeforeRelease() noexcept;

  Adapter& adapter;
  cache::MutationGuard& guard;
  Session* session;
  std::size_t position{0};
  std::vector<float> logits;
  std::shared_ptr<const TextLoraSelection> lora_selection;
  std::vector<ActiveLoraTerm> lora_terms;
  bool restoring{false};
  std::atomic<bool> failed{false};
  std::atomic<std::size_t> pending{0};
  std::mutex jobs_mutex;
  std::vector<std::shared_ptr<Job>> jobs;
  std::vector<cache::ComponentPosition> expected;
  std::vector<Coverage> coverage;
};

class Adapter final : public cache::Adapter {
public:
  Adapter(Engine& engine, cache::Identity identity)
      : engine_(engine),
        context_(static_cast<std::uint32_t>(engine.context())),
        identity_(std::move(identity)) {
    Session* probe = engine_.Create();
    std::size_t row = 0;
    for (const auto& m : engine_.Rows(probe))
      row += m.bytes;
    for (const auto& m : engine_.StateAt(probe, 0))
      state_bytes_ += m.bytes;
    engine_.Destroy(probe);
    descriptors_ = {
        {.id = kRowsId,
         .layout_version = 1,
         .kind = cache::ComponentKind::kAppendRows,
         .row_bytes = row,
         .rows_per_chunk = kChunkRows},
        {.id = kStateId,
         .layout_version = 1,
         .kind = cache::ComponentKind::kPrivateState,
         .state_bytes = state_bytes_},
        {.id = kLogitsId,
         .layout_version = 1,
         .kind = cache::ComponentKind::kPrivateState,
         .state_bytes = static_cast<std::size_t>(engine_.vocab()) * sizeof(float)},
    };
  }

  std::vector<cache::BackingClass> BackingPlan(std::size_t ram) const override {
    const auto budget =
        ram > kBackingReserve ? (ram - kBackingReserve) / 10 * 9 : 0;
    const auto blocks =
        budget > kBackingHeader
            ? (budget - kBackingHeader) / (kBackingPage + kBackingBlockMetadata)
            : 0;
    if (!blocks)
      return {};
    return {
        {kBackingPage, blocks, kBackingHeader + blocks * kBackingBlockMetadata}};
  }
  cache::Capabilities GetCapabilities() const override {
    return {.continuation = true, .persistent_encoding = true};
  }
  std::span<const cache::ComponentDescriptor> Components() const override {
    return descriptors_;
  }
  cache::Identity CompatibilityIdentity() const override { return identity_; }
  std::unique_ptr<cache::Slot> CreateSlot(cache::MutationGuard& guard) override {
    return std::make_unique<Slot>(*this, guard);
  }
  std::vector<cache::ComponentPosition> Positions(
      const cache::Slot& slot) const override {
    const auto& state = As(slot);
    if (!state.IsValid())
      throw std::logic_error("cannot query an invalid NemoChonk EXL3 slot");
    return PositionsAt(state.position);
  }
  std::vector<Rows> PlanPrefill(const cache::Slot& slot, Rows first,
                                Rows end) const override {
    const auto& state = As(slot);
    if (!state.IsValid() || first > end || end > context_)
      throw std::invalid_argument("invalid NemoChonk EXL3 prefill plan");
    const auto batch = static_cast<Rows>(engine_.chunk());
    std::vector<Rows> result;
    while (first < end) {
      first += std::min(end - first, batch);
      result.push_back(first);
    }
    return result;
  }
  void BeginRestore(
      cache::Slot& slot,
      std::span<const cache::ComponentPosition> positions) override {
    auto& state = As(slot);
    if (state.restoring || state.failed || state.pending)
      throw std::logic_error("settle transfers before BeginRestore");
    if (positions.size() != descriptors_.size())
      throw std::invalid_argument("incomplete restore positions");
    std::vector<cache::ComponentPosition> ordered;
    for (const auto& d : descriptors_) {
      if (std::ranges::count(positions, d.id, &cache::ComponentPosition::id) !=
          1)
        throw std::invalid_argument("missing or duplicate frontier");
      ordered.push_back(
          *std::ranges::find(positions, d.id, &cache::ComponentPosition::id));
    }
    const auto n = ordered.front().valid_rows;
    if (n >= context_ || !n || ordered != PositionsAt(n))
      throw std::invalid_argument("invalid restore frontier");
    state.guard.BeforeOverwrite(kRowsId, 0, context_);
    state.expected = std::move(ordered);
    state.coverage.assign(descriptors_.size(), {});
    state.logits.assign(static_cast<std::size_t>(engine_.vocab()), 0.0F);
    engine_.Reset(state.session);
    state.restoring = true;
  }
  cache::Completion CapturePrivate(const cache::Slot& slot,
                                   cache::ComponentId id,
                                   std::span<std::byte> bytes,
                                   cache::Stream& stream) override {
    return CapturePrivatePiece(slot, id, 0, bytes, stream);
  }
  cache::Completion CapturePrivatePiece(const cache::Slot& slot,
                                        cache::ComponentId id,
                                        std::size_t offset,
                                        std::span<std::byte> bytes,
                                        cache::Stream& stream) override {
    auto& state = As(const_cast<cache::Slot&>(slot));
    if (!state.IsValid() || state.position == 0 ||
        state.logits.size() != static_cast<std::size_t>(engine_.vocab())) {
      throw std::logic_error("cannot capture empty or invalid slot");
    }
    CheckPiece(id, offset, bytes.size());
    return Transfer(state, false, stream, [&](hip::TransferStream& transfer) {
      if (id == kLogitsId) {
        std::memcpy(bytes.data(),
                    reinterpret_cast<const std::byte*>(state.logits.data()) +
                        offset,
                    bytes.size());
        return;
      }
      ForState(state, state.position, offset, bytes.size(),
               [&](std::byte* device, std::size_t at, std::size_t n) {
                 CheckHip(hipMemcpyAsync(bytes.data() + at, device, n,
                                         hipMemcpyDeviceToHost,
                                         transfer.Native()),
                          "capture private");
               });
    });
  }
  cache::Completion LoadPrivate(cache::Slot& slot, cache::ComponentId id,
                                std::span<const std::byte> bytes,
                                cache::Stream& stream) override {
    return LoadPrivatePiece(slot, id, 0, bytes, stream);
  }
  cache::Completion LoadPrivatePiece(cache::Slot& slot, cache::ComponentId id,
                                     std::size_t offset,
                                     std::span<const std::byte> bytes,
                                     cache::Stream& stream) override {
    auto& state = As(slot);
    if (!state.restoring || state.failed)
      throw std::logic_error("load requires active restore");
    try {
      CheckPiece(id, offset, bytes.size());
      {
        const std::lock_guard lock(state.jobs_mutex);
        state.coverage[id == kStateId ? 1 : 2].emplace_back(
            offset, offset + bytes.size());
      }
      return Transfer(state, true, stream, [&](hip::TransferStream& transfer) {
        if (id == kLogitsId) {
          std::memcpy(reinterpret_cast<std::byte*>(state.logits.data()) + offset,
                      bytes.data(), bytes.size());
          return;
        }
        ForState(state, state.expected.front().valid_rows, offset, bytes.size(),
                 [&](std::byte* device, std::size_t at, std::size_t n) {
                   CheckHip(hipMemcpyAsync(device, bytes.data() + at, n,
                                           hipMemcpyHostToDevice,
                                           transfer.Native()),
                            "load private");
                 });
      });
    } catch (...) {
      state.failed = true;
      throw;
    }
  }
  cache::Completion CopyRowsOut(const cache::Slot& slot, cache::ComponentId id,
                                Rows first, Rows end,
                                std::span<std::byte> bytes,
                                cache::Stream& stream) override {
    auto& state = As(const_cast<cache::Slot&>(slot));
    if (!state.IsValid())
      throw std::logic_error("cannot read invalid slot");
    const auto row = descriptors_[0].row_bytes;
    if (id != kRowsId || first > end || end > state.position ||
        bytes.size() != (end - first) * row)
      throw std::invalid_argument("invalid row capture");
    return Transfer(state, false, stream, [&](hip::TransferStream& transfer) {
      if (bytes.empty())
        return;
      std::size_t offset = 0;
      for (const auto& part : engine_.Rows(state.session)) {
        CheckHip(hipMemcpy2DAsync(
                     bytes.data() + offset, row,
                     static_cast<const std::byte*>(part.device) +
                         first * part.bytes,
                     part.bytes, part.bytes, end - first, hipMemcpyDeviceToHost,
                     transfer.Native()),
                 "copy rows out");
        offset += part.bytes;
      }
    });
  }
  cache::Completion CopyRowsIn(cache::Slot& slot, cache::ComponentId id,
                               Rows first, Rows end,
                               std::span<const std::byte> bytes,
                               cache::Stream& stream) override {
    auto& state = As(slot);
    if (!state.restoring || state.failed)
      throw std::logic_error("load requires active restore");
    try {
      const auto row = descriptors_[0].row_bytes;
      if (id != kRowsId || first > end || end > state.expected[0].valid_rows ||
          bytes.size() != (end - first) * row)
        throw std::invalid_argument("invalid row restore");
      {
        const std::lock_guard lock(state.jobs_mutex);
        state.coverage[0].emplace_back(first * row, end * row);
      }
      return Transfer(state, true, stream, [&](hip::TransferStream& transfer) {
        if (bytes.empty())
          return;
        std::size_t offset = 0;
        for (const auto& part : engine_.Rows(state.session)) {
          CheckHip(hipMemcpy2DAsync(
                       static_cast<std::byte*>(part.device) + first * part.bytes,
                       part.bytes, bytes.data() + offset, row, part.bytes,
                       end - first, hipMemcpyHostToDevice, transfer.Native()),
                   "copy rows in");
          offset += part.bytes;
        }
      });
    } catch (...) {
      state.failed = true;
      throw;
    }
  }
  bool Validate(cache::Slot& slot,
                std::span<const cache::ComponentPosition> positions) override {
    auto& state = As(slot);
    if (!state.restoring)
      throw std::logic_error("validate requires active restore");
    const auto refuse = [&] {
      state.failed = true;
      return false;
    };
    if (state.failed || state.pending ||
        positions.size() != state.expected.size())
      return refuse();
    for (std::size_t i = 0; i < state.expected.size(); ++i) {
      if (std::ranges::count(positions, state.expected[i]) != 1)
        return refuse();
      const auto& d = descriptors_[i];
      const auto total = d.row_bytes ? state.expected[i].valid_rows * d.row_bytes
                                     : d.state_bytes;
      if (!Covered(state.coverage[i], total))
        return refuse();
    }
    state.position = state.expected.front().valid_rows;
    engine_.Restore(state.session, static_cast<int>(state.position));
    state.restoring = false;
    state.coverage.clear();
    state.expected.clear();
    return true;
  }
  bool Invalidate(cache::Slot& slot) noexcept override {
    Slot* resetting = nullptr;
    try {
      auto& state = As(slot);
      if (state.pending)
        return false;
      resetting = &state;
      state.BeforeRelease();
      state.position = 0;
      engine_.Reset(state.session);
      state.logits.clear();
      state.failed = false;
      state.restoring = false;
      state.expected.clear();
      state.coverage.clear();
      state.guard.AfterReset();
      return true;
    } catch (...) {
      if (resetting)
        resetting->failed = true;
      return false;
    }
  }

  Slot& As(cache::Slot& slot) const {
    auto& state = dynamic_cast<Slot&>(slot);
    if (&state.adapter != this)
      throw std::invalid_argument("slot belongs to another adapter");
    return state;
  }
  const Slot& As(const cache::Slot& slot) const {
    return As(const_cast<cache::Slot&>(slot));
  }
  std::uint32_t Context() const { return context_; }
  Engine& engine() const { return engine_; }

private:
  std::vector<cache::ComponentPosition> PositionsAt(Rows tokens) const {
    return {{kRowsId, tokens}, {kStateId, tokens}, {kLogitsId, tokens}};
  }
  void CheckPiece(cache::ComponentId id, std::size_t offset,
                  std::size_t size) const {
    const std::size_t total =
        id == kLogitsId
            ? static_cast<std::size_t>(engine_.vocab()) * sizeof(float)
        : id == kStateId ? state_bytes_
                         : 0;
    if ((id != kLogitsId && id != kStateId) || offset > total ||
        size > total - offset) {
      throw std::invalid_argument("invalid private piece");
    }
  }
  void ForState(
      Slot& state, std::size_t position, std::size_t offset, std::size_t size,
      const std::function<void(std::byte*, std::size_t, std::size_t)>& fn)
      const {
    std::size_t at = 0;
    for (const auto& part :
         engine_.StateAt(state.session, static_cast<int>(position))) {
      const std::size_t a = std::max(offset, at);
      const std::size_t b = std::min(offset + size, at + part.bytes);
      if (a < b)
        fn(static_cast<std::byte*>(part.device) + (a - at), a - offset, b - a);
      at += part.bytes;
    }
  }
  cache::Completion Transfer(
      Slot& state, bool load, cache::Stream& stream,
      const std::function<void(hip::TransferStream&)>& submit) {
    auto& hip_stream = dynamic_cast<hip::TransferStream&>(stream);
    auto job = std::make_shared<Slot::Job>();
    job->owner = &state;
    job->load = load;
    auto signal = std::make_unique<Slot::Signal>(job);
    {
      const std::lock_guard lock(state.jobs_mutex);
      std::erase_if(state.jobs,
                    [](const auto& previous) { return previous->Settled(); });
      state.jobs.push_back(job);
    }
    ++state.pending;
    try {
      submit(hip_stream);
      job->completion.emplace(hip_stream.Complete());
    } catch (...) {
      (void)hip_stream.Synchronize();
      job->result = TransferResult::kFailed;
      --state.pending;
      if (load)
        state.failed = true;
      throw;
    }
    return cache::Completion(std::move(signal));
  }

  Engine& engine_;
  std::uint32_t context_;
  cache::Identity identity_;
  std::size_t state_bytes_{0};
  std::vector<cache::ComponentDescriptor> descriptors_;
};

Slot::Slot(Adapter& adapter, cache::MutationGuard& guard)
    : adapter(adapter), guard(guard), session(adapter.engine().Create()) {}
Slot::~Slot() {
  for (const auto& job : jobs)
    (void)job->Wait();
  BeforeRelease();
  adapter.engine().Destroy(session);
}
void Slot::BeforeRelease() noexcept {
  guard.BeforeRelease(kRowsId, 0, adapter.Context());
}

sampling::TextSamplingDefaults SamplingDefaults() {
  const sampling::TextSamplingValues v{
      .temperature = 1.0F, .top_k = 0, .top_p = 1.0F, .min_p = 0.005F};
  return {v, v, v};
}

class RunnerState final : public TextRunnerState {
public:
  RunnerState(Adapter& adapter, Slot& slot) : adapter_(&adapter), slot_(&slot) {}
  void SetCancellationCheck(const CancellationCheck& check) override {
    cancelled = check;
  }
  void Invalidate() noexcept override {
    pending_token.reset();
    (void)adapter_->Invalidate(*slot_);
  }
  Slot& slot() const { return *slot_; }
  Adapter& adapter() const { return *adapter_; }

  CancellationCheck cancelled;
  std::shared_ptr<const PromptContext> prompt;
  std::optional<std::int32_t> pending_token;

private:
  Adapter* adapter_;
  Slot* slot_;
};

RunnerState& RequireState(TextRunnerState& s) {
  auto* st = dynamic_cast<RunnerState*>(&s);
  if (!st)
    throw std::invalid_argument("not a NemoChonk EXL3 runner state");
  return *st;
}
const RunnerState& RequireState(const TextRunnerState& s) {
  return RequireState(const_cast<TextRunnerState&>(s));
}

bool SameLoraTerms(const std::vector<ActiveLoraTerm>& a,
                   const std::vector<ActiveLoraTerm>& b) {
  if (a.size() != b.size())
    return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i].patch != b[i].patch || a[i].multiplier != b[i].multiplier)
      return false;
  }
  return true;
}

class PeftLoraCapability final : public TextLoraCapability {
public:
  explicit PeftLoraCapability(Engine& engine) : engine_(engine) {}

  TextLoraRegistration Register(const std::string& raw_path) override {
    namespace fs = std::filesystem;
    fs::path st_path(raw_path);
    fs::path cfg_path;
    std::error_code ec;
    if (fs::is_directory(st_path, ec)) {
      cfg_path = st_path / "adapter_config.json";
      st_path /= "adapter_model.safetensors";
    } else if (st_path.has_parent_path()) {
      cfg_path = st_path.parent_path() / "adapter_config.json";
    }
    if (!fs::is_regular_file(st_path, ec)) {
      throw std::invalid_argument("LoRA safetensors not found at " +
                                  st_path.string());
    }

    float alpha = 0.0F;
    bool has_alpha = false;
    std::string cfg_text;
    if (!cfg_path.empty() && fs::is_regular_file(cfg_path, ec)) {
      std::ifstream in(cfg_path, std::ios::binary);
      cfg_text.assign(std::istreambuf_iterator<char>(in), {});
      if (!cfg_text.empty()) {
        const auto cfg = json::parse(cfg_text);
        if (const auto* a = cfg.find("lora_alpha"); a && a->is_number()) {
          alpha = static_cast<float>(a->as_double());
          has_alpha = true;
        }
      }
    }

    std::string map_err;
    auto mapped = platform::ReadOnlyMappedFile::Open(st_path, &map_err);
    if (!mapped.valid() || mapped.size() < 8) {
      throw std::invalid_argument("cannot map LoRA safetensors " +
                                  st_path.string() + ": " + map_err);
    }

    crypto::Sha256Hasher hasher;
    hasher.Update({mapped.data(), mapped.size()});
    if (!cfg_text.empty()) {
      hasher.Update({reinterpret_cast<const std::uint8_t*>(cfg_text.data()),
                     cfg_text.size()});
    }
    const std::string fingerprint = hasher.FinishHex();

    std::uint64_t hlen = 0;
    std::memcpy(&hlen, mapped.data(), 8);
    if (hlen > mapped.size() - 8)
      throw std::invalid_argument("corrupt LoRA safetensors header");
    const auto header = json::parse(std::string_view(
        reinterpret_cast<const char*>(mapped.data()) + 8, hlen));
    const std::uint8_t* payload = mapped.data() + 8 + hlen;

    struct RawEntry {
      std::string dtype;
      int d0{0}, d1{0};
      const std::uint8_t* ptr{nullptr};
      std::size_t bytes{0};
    };
    std::map<std::string, RawEntry> entries;
    for (const auto& [name, meta] : header.members()) {
      if (name == "__metadata__")
        continue;
      const auto* sh = meta.find("shape");
      const auto* offs = meta.find("data_offsets");
      if (!sh || sh->size() != 2 || !offs || offs->size() != 2)
        throw std::invalid_argument("LoRA tensor " + name + " is not 2D");
      const std::uint64_t b0 = offs->items()[0].as_size();
      const std::uint64_t b1 = offs->items()[1].as_size();
      if (b1 < b0 || b1 > mapped.size() - 8 - hlen)
        throw std::invalid_argument("LoRA tensor out of bounds: " + name);
      const std::size_t d0 = sh->items()[0].as_size();
      const std::size_t d1 = sh->items()[1].as_size();
      if (d0 == 0 || d1 == 0 || d0 > 1'000'000 || d1 > 1'000'000)
        throw std::invalid_argument("invalid LoRA tensor shape: " + name);
      entries[name] = {meta.member_str("dtype"),
                       static_cast<int>(d0),
                       static_cast<int>(d1),
                       payload + b0, static_cast<std::size_t>(b1 - b0)};
    }

    auto to_fp32 = [](const RawEntry& e) -> std::vector<float> {
      if (e.d0 <= 0 || e.d1 <= 0)
        throw std::invalid_argument("invalid LoRA tensor shape");
      std::size_t elem_bytes = 0;
      if (e.dtype == "F32") {
        elem_bytes = 4;
      } else if (e.dtype == "BF16" || e.dtype == "F16") {
        elem_bytes = 2;
      } else {
        throw std::invalid_argument("unsupported LoRA dtype: " + e.dtype);
      }
      const std::size_t n =
          static_cast<std::size_t>(e.d0) * static_cast<std::size_t>(e.d1);
      if (e.bytes % elem_bytes != 0 || e.bytes / elem_bytes != n)
        throw std::invalid_argument(
            "LoRA tensor byte length does not match shape/dtype: " + e.dtype);
      std::vector<float> out(n);
      if (e.dtype == "F32") {
        std::memcpy(out.data(), e.ptr, e.bytes);
      } else if (e.dtype == "BF16") {
        const auto* p = reinterpret_cast<const std::uint16_t*>(e.ptr);
        for (std::size_t i = 0; i < n; ++i)
          out[i] = Bf16BitsToFloat(p[i]);
      } else {
        const auto* p = reinterpret_cast<const std::uint16_t*>(e.ptr);
        for (std::size_t i = 0; i < n; ++i)
          out[i] = HalfToFloat(p[i]);
      }
      return out;
    };

    auto handle = std::make_shared<LoraDeviceHandle>();
    std::vector<std::uint32_t> ranks;

    for (const auto& [name, a_entry] : entries) {
      constexpr std::string_view kSuffixA = ".lora_A.weight";
      if (!std::string_view(name).ends_with(kSuffixA))
        continue;
      const std::string stem = name.substr(0, name.size() - kSuffixA.size());
      const auto it_b = entries.find(stem + ".lora_B.weight");
      if (it_b == entries.end())
        throw std::invalid_argument("missing lora_B.weight for " + stem);
      const auto& b_entry = it_b->second;

      std::string rel = stem;
      for (std::string_view pfx : {"base_model.model.model.language_model.",
                                   "base_model.model.", "model.language_model."}) {
        if (std::string_view(rel).starts_with(pfx)) {
          rel.erase(0, pfx.size());
          break;
        }
      }
      constexpr std::string_view kLayers = "layers.";
      if (!std::string_view(rel).starts_with(kLayers))
        throw std::invalid_argument("unsupported LoRA target module: " + stem);
      rel.erase(0, kLayers.size());
      const auto dot = rel.find('.');
      if (dot == std::string::npos)
        throw std::invalid_argument("malformed LoRA layer module: " + stem);
      const int layer = std::stoi(rel.substr(0, dot));
      if (layer < 0 || layer >= 40)
        throw std::invalid_argument("LoRA layer index out of range: " + stem);
      const std::string site = rel.substr(dot + 1);

      LoraSiteKind kind{};
      int expected_in = 0;
      int expected_out = 3072;
      if (site == "mixer.o_proj") {
        kind = LoraSiteKind::kMixerOut;
        expected_in = engine_.mixer_in_features(layer);
      } else if (site == "ffn.routed_expert_up_proj" &&
                 engine_.layer_has_moe(layer)) {
        kind = LoraSiteKind::kRoutedUp;
        expected_in = 768;
      } else if (site == "ffn.shared_w2" && engine_.layer_has_moe(layer)) {
        kind = LoraSiteKind::kSharedW2;
        expected_in = 4096;
      } else if (site == "ffn.w2" && engine_.layer_has_dense(layer)) {
        kind = LoraSiteKind::kDenseW2;
        expected_in = 12288;
      } else {
        throw std::invalid_argument("unsupported NemoChonk LoRA target: " +
                                    stem);
      }

      const int rank = a_entry.d0;
      if (rank <= 0 || rank > 64 || a_entry.d1 != expected_in ||
          b_entry.d0 != expected_out || b_entry.d1 != rank) {
        throw std::invalid_argument("LoRA shape mismatch on " + stem);
      }

      const auto host_a = to_fp32(a_entry);
      const auto host_b = to_fp32(b_entry);
      void *da = nullptr, *db = nullptr;
      CheckHip(gufo::hip::AllocateDevice(&da, host_a.size() * 4), "lora A");
      handle->device_buffers.push_back(da);
      handle->device_bytes += host_a.size() * 4;
      CheckHip(gufo::hip::AllocateDevice(&db, host_b.size() * 4), "lora B");
      handle->device_buffers.push_back(db);
      handle->device_bytes += host_b.size() * 4;
      CheckHip(hipMemcpy(da, host_a.data(), host_a.size() * 4,
                         hipMemcpyHostToDevice),
               "upload lora A");
      CheckHip(hipMemcpy(db, host_b.data(), host_b.size() * 4,
                         hipMemcpyHostToDevice),
               "upload lora B");

      const std::size_t pair_idx = ranks.size();
      ranks.push_back(static_cast<std::uint32_t>(rank));
      handle->patches.push_back({layer, kind, rank, expected_in, expected_out,
                                 static_cast<const float*>(da),
                                 static_cast<const float*>(db), pair_idx});
    }

    if (handle->patches.empty())
      throw std::invalid_argument("LoRA file contains no valid NemoChonk pairs");
    if (!has_alpha)
      alpha = static_cast<float>(ranks.front());
    handle->alpha = alpha;
    total_lora_bytes_ += handle->device_bytes;

    TextLoraRegistration reg;
    reg.handle = handle;
    reg.fingerprint = fingerprint;
    reg.alpha = alpha;
    reg.ranks = std::move(ranks);
    reg.kind = TextAdapterKind::kLora;
    return reg;
  }

  void Install(TextRunnerState& state,
               std::shared_ptr<const TextLoraSelection> selection) const override {
    auto& st = RequireState(state);
    auto& slot = st.slot();
    std::vector<ActiveLoraTerm> next_terms;
    if (selection != nullptr) {
      for (const auto& term : *selection) {
        const auto* h =
            dynamic_cast<const LoraDeviceHandle*>(term.handle.get());
        if (h == nullptr)
          throw std::invalid_argument("foreign LoRA handle");
        for (const auto& patch : h->patches) {
          float mult = 0.0F;
          if (patch.pair_index < term.multipliers.size()) {
            mult = term.multipliers[patch.pair_index];
          } else {
            mult = term.scale * (h->alpha / static_cast<float>(patch.rank));
          }
          if (mult != 0.0F)
            next_terms.push_back({&patch, mult});
        }
      }
    }

    if (!SameLoraTerms(slot.lora_terms, next_terms)) {
      if (slot.position > 0)
        (void)st.adapter().Invalidate(slot);
      slot.lora_terms = std::move(next_terms);
      engine_.SetSessionLora(slot.session, slot.lora_terms);
    }
    slot.lora_selection = std::move(selection);
  }

  [[nodiscard]] std::size_t allocated_bytes() const noexcept {
    return total_lora_bytes_;
  }

private:
  Engine& engine_;
  std::size_t total_lora_bytes_{0};
};

// ---- Main Runner ----
class Runner final : public HipTextModelRunner {
public:
  Runner(std::string model_id, std::unique_ptr<nt::Tokenizer> tokenizer,
         std::unique_ptr<Engine> engine, std::unique_ptr<v::VisionEncoder> vision,
         std::size_t sessions, int drafts, const std::string& fingerprint)
      : model_id_(std::move(model_id)),
        tokenizer_(std::move(tokenizer)),
        engine_(std::move(engine)),
        vision_(std::move(vision)),
        lora_(*engine_),
        sessions_(sessions),
        drafts_(engine_->has_mtp() ? drafts : 0) {
    const std::string fp =
        fingerprint.empty() ? engine_->pack().Identity() : fingerprint;
    const std::string id =
        "schema=gufo-text-continuation-v2\nmodel_kind=nemochonk_exl3\n"
        "artifact_id=safetensors:" +
        fp + "\nstate_abi=" + std::string(kStateAbi) +
        "\ncontext_tokens=" + std::to_string(engine_->context()) +
        "\nhas_mtp=" + (engine_->has_mtp() ? "1" : "0") + "\n";
    identity_.assign(id.begin(), id.end());

    if (vision_) {
      vision_identity_ = "nemochonk-exl3-vision-v1:" + vision_->identity();
      const auto img = tokenizer_->FindSpecial(nt::control::kImg);
      const auto brk = tokenizer_->FindSpecial(nt::control::kImgBreak);
      const auto end = tokenizer_->FindSpecial(nt::control::kImgEnd);
      if (!img || !brk || !end)
        throw std::runtime_error("tekken.json missing [IMG] control tokens");
      image_ids_ = {*img, *brk, *end};
      CheckHip(hipStreamCreateWithFlags(&vision_stream_, hipStreamNonBlocking),
               "vision stream");
    }
  }

  ~Runner() override {
    if (vision_stream_ != nullptr)
      (void)hipStreamDestroy(vision_stream_);
  }

  TextLoraCapability* TextLora() override { return &lora_; }

  std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger& ledger, std::size_t) const override {
    return hip::CreateHipComponentCacheResources(
        std::make_unique<Adapter>(*engine_, identity_), ledger,
        {[] { return HostSnapshotCeilingBytes(); },
         [](std::string_view m) { Log(m); }, [](std::string_view m) { Log(m); },
         kBatchTransferStreams + sessions_});
  }

  std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& a = dynamic_cast<Adapter&>(adapter);
    return std::make_unique<RunnerState>(a, a.As(slot));
  }

  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    if (RequireState(state).slot().position != position)
      throw std::logic_error("NemoChonk EXL3 component state position differs");
  }

  std::size_t CheckpointPosition(const TextRunnerState& state) const override {
    return RequireState(state).slot().position;
  }

  TextRunnerDescriptor Descriptor() const override {
    return {.model_id = model_id_,
            .state_abi = std::string(kStateAbi),
            .max_context = Context(),
            .capabilities =
                TextRunnerCapabilities{.supports_vision = vision_ != nullptr,
                                       .incremental_prefill = true,
                                       .final_token_advance_required = false,
                                       .incremental_text_is_exact = true,
                                       .multi_token_decode = drafts_ > 0,
                                       .prefix_reuse = true},
            .sampling_defaults = SamplingDefaults(),
            .scheduling = {
                .pass_tokens = static_cast<std::size_t>(engine_->chunk()),
                .max_layer_groups = 1U,
                .max_yield_decode_width = 1U}};
  }

  TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_b = 0, total_b = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess)
      capacity = free_b;
    const std::size_t vis_bytes =
        (vision_ && vision_->is_uploaded()) ? vision_->resident_bytes() : 0;
    TextRunnerResourceClaim claim{};
    claim.resident_weights_bytes = engine_->weight_bytes() +
                                   engine_->scratch_bytes() + vis_bytes +
                                   lora_.allocated_bytes();
    claim.state_capacity_bytes = capacity;
    claim.per_request_state_bytes = engine_->session_bytes();
    claim.temporary_scratch_bytes = 0;
    const std::size_t headroom = QueryEffectiveHeadroomBytes();
    const std::size_t cgroup_safe_snap =
        headroom > (std::size_t{2} << 30)
            ? (headroom - (std::size_t{2} << 30)) / 2
            : (std::size_t{128} << 20);
    const std::size_t snap_cap =
        std::min({HostSnapshotBudgetBytes(), kRamCacheBytes, cgroup_safe_snap});
    claim.retained_snapshot_capacity_bytes = snap_cap;
    claim.retained_snapshot_ceiling_bytes = std::min(
        HostSnapshotCeilingBytes(), std::max(snap_cap, cgroup_safe_snap));
    claim.requires_device_runtime_lock = true;
    return claim;
  }

  std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }

  void Idle() const override {
    const std::lock_guard lock(mutex_);
    image_cache_.ClearRows();
  }

  // ---- Text & Vision Prompt Frontend ----
  std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        static_cast<std::uint32_t>(tokenizer_->VocabSize()),
        [this](std::uint32_t id) {
          const bool stop = tokenizer_->IsStop(id);
          return sampling::ConstraintVocabulary::Piece{
              stop ? std::string{} : PieceOf(id), stop};
        });
  }

  std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(tokenizer_->VocabSize());
  }
  std::string ToolDialectId() const override { return std::string(dl::kId); }
  ReasoningTags ReasoningBudgetTags() const override {
    return {dl::kThinkOpen, dl::kThinkClose, {dl::kThinkClose}};
  }
  ReasoningMarkup ReasoningDelimiters() const override {
    return {std::string(dl::kThinkOpen), std::string(dl::kThinkClose),
            /*repeats=*/true};
  }

  std::vector<TextRunnerToken> Tokenize(std::string_view text) const override {
    const auto ids = tokenizer_->Encode(text, false);
    return {ids.begin(), ids.end()};
  }
  std::vector<TextRunnerToken> TokenizeControl(
      std::string_view text) const override {
    const auto ids = tokenizer_->Encode(text, true);
    return {ids.begin(), ids.end()};
  }

  std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    auto p = PreparePrompt(request);
    if (!p)
      return std::nullopt;
    return std::move(p->tokens);
  }

  std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    std::vector<std::unique_ptr<ImageEntry>> images;
    std::vector<nt::ImageTokens> grids;
    for (const auto* part : ga::Images(request)) {
      if (!vision_) {
        throw std::invalid_argument(
            "image input requires vision weights in checkpoint or --mmproj");
      }
      if (!part->bytes || part->bytes->empty())
        throw std::invalid_argument("empty image");
      auto entry = std::make_unique<ImageEntry>();
      entry->image = Decoded(*part->bytes);
      grids.push_back({entry->image->grid.cols, entry->image->grid.rows});
      images.push_back(std::move(entry));
    }
    const nt::Rendered rendered = ga::Render(request);
    nt::PromptTokens pt;
    std::string err;
    if (!nt::Tokenize(*tokenizer_, rendered, grids, &pt, &err))
      throw std::invalid_argument("NemoChonk prompt: " + err);

    TextPreparedPrompt p;
    p.tokens.assign(pt.ids.begin(), pt.ids.end());
    if (!images.empty()) {
      if (pt.images.size() != images.size())
        throw std::logic_error("NemoChonk prompt lost an image");
      for (const auto& span : pt.images)
        images.at(static_cast<std::size_t>(span.image))->first = span.first;
      std::stable_sort(
          images.begin(), images.end(),
          [](const auto& a, const auto& b) { return a->first < b->first; });
      auto context = std::make_shared<PromptContext>();
      context->images = std::move(images);
      context->vision_identity = vision_identity_;
      context->ids = image_ids_;
      context->IdentifyImages();
      p.context = std::move(context);
    }
    p.shared_prefix_tokens = pt.shared_prefix_tokens;
    p.cache_prefix_tokens = pt.stable_prefix_tokens;
    return p;
  }

  std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    const auto p = PreparePrompt(request);
    return p ? std::optional<std::size_t>(p->tokens.size()) : std::nullopt;
  }

  std::optional<std::string> RenderPrompt(
      const ChatRequest& request) const override {
    return ga::Render(request).Text();
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    auto& st = RequireState(state);
    auto prompt = std::dynamic_pointer_cast<const PromptContext>(context);
    if (context != nullptr && prompt == nullptr)
      throw std::invalid_argument("unsupported prompt context");
    st.prompt = std::move(prompt);
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> /*prefix*/) const override {
    RequireState(state).pending_token.reset();
  }

  std::string Decode(std::span<const TextRunnerToken> tokens) const override {
    std::string out;
    for (const auto t : tokens)
      out += PieceOf(t);
    return out;
  }

  // ---- Prefill & Decode ----
  TextPrefillStep Prefill(TextRunnerState& state,
                          std::span<const TextRunnerToken> prompt,
                          std::size_t offset,
                          std::size_t max_input_tokens) const override {
    auto& st = RequireState(state);
    auto& slot = st.slot();
    if (offset != slot.position || offset >= prompt.size())
      throw std::logic_error("NemoChonk EXL3 prefill offset mismatch");
    if (st.cancelled && st.cancelled())
      return {.consumed_tokens = 0, .decode_ready = false, .interrupted = true};

    const std::size_t n =
        std::min({std::max<std::size_t>(max_input_tokens, 1),
                  prompt.size() - offset,
                  static_cast<std::size_t>(engine_->chunk())});
    if (offset + n > Context())
      throw std::invalid_argument("NemoChonk EXL3 prompt exceeds context");

    const auto input_rows = ImageInputRows(st, offset, n);
    std::vector<std::int32_t> tokens(n);
    std::ranges::transform(prompt.subspan(offset, n), tokens.begin(),
                           [this](auto t) { return Id(t); });

    const bool last = (offset + n == prompt.size());
    const std::lock_guard lock(mutex_);
    slot.BeforeWrite(offset, offset + n);
    st.pending_token.reset();
    bool completed = false;
    try {
      completed = engine_->Append(slot.session, tokens, input_rows,
                                  last ? &slot.logits : nullptr, st.cancelled,
                                  {}, /*prefill=*/true);
    } catch (...) {
      slot.logits.clear();
      slot.failed = true;
      throw;
    }
    if (!completed) {
      st.Invalidate();
      return {.consumed_tokens = 0, .decode_ready = false, .interrupted = true};
    }
    if (last)
      VerifyFiniteLogits(slot.logits);
    slot.position += n;
    return {.consumed_tokens = n, .decode_ready = last};
  }

  TextDecodeSelection SelectNext(TextRunnerState& state,
                                 sampling::SamplerState& sampler) const override {
    auto& st = RequireState(state);
    auto& slot = st.slot();
    if (st.pending_token) {
      const std::int32_t pending = *st.pending_token;
      EvaluateOne(st, slot, pending);
    }
    if (slot.position >= Context())
      return {.stop = true, .token = {}, .piece = {}, .logprobs = {}};
    if (slot.logits.empty())
      throw std::logic_error("NemoChonk EXL3 selection without logits");
    VerifyFiniteLogits(slot.logits);
    const auto token = sampler.Sample(slot.logits);
    const bool stop = state.stop_at_eos() && tokenizer_->IsStop(token);
    return {.stop = stop,
            .token = token,
            .piece = stop ? std::string{} : PieceOf(token),
            .logprobs = sampling::CollectLogprobs(slot.logits, token,
                                                  sampler.config().logprobs)};
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& st = RequireState(state);
    auto& slot = st.slot();
    const std::int32_t t = Id(token);
    if (slot.position >= Context())
      throw std::invalid_argument("NemoChonk EXL3 decode exceeds context");
    if (st.pending_token && *st.pending_token != t)
      throw std::logic_error("NemoChonk EXL3 advance differs from emitted");
    EvaluateOne(st, slot, t);
  }

  TextDecodeStep DecodeStep(TextRunnerState& state, std::size_t max_tokens,
                            sampling::SamplerState& sampler) const override {
    if (!drafts_)
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    TextDecodeStep step, full;
    full.stop = true;
    if (max_tokens == 0)
      return step;

    auto& st = RequireState(state);
    auto& slot = st.slot();
    const std::size_t vocab = tokenizer_->VocabSize();
    sampling::SamplerState local = sampler;
    struct RngBack {
      sampling::SamplerState &to, &from;
      ~RngBack() { to.CopyDrawStateFrom(from); }
    } rng_back{sampler, local};

    std::int32_t token = 0;
    const auto emit = [&](const float* row_ptr) {
      const std::span<const float> row(row_ptr, vocab);
      VerifyFiniteLogits(row);
      token = static_cast<std::int32_t>(local.Sample(row));
      auto lp = sampling::CollectLogprobs(
          row, static_cast<TextRunnerToken>(token), sampler.config().logprobs);
      if (state.stop_at_eos() &&
          tokenizer_->IsStop(static_cast<nt::TokenId>(token))) {
        step.stop = true;
        step.terminal_logprobs = std::move(lp);
        return false;
      }
      step.selections.push_back(
          {.stop = false,
           .token = static_cast<TextRunnerToken>(token),
           .piece = PieceOf(static_cast<TextRunnerToken>(token)),
           .logprobs = std::move(lp)});
      local.Accept(static_cast<sampling::TokenId>(token));
      return step.selections.size() < max_tokens;
    };

    if (!st.pending_token) {
      if (slot.position >= Context())
        return full;
      if (slot.logits.empty())
        throw std::logic_error("NemoChonk EXL3 selection without logits");
      const bool more = emit(slot.logits.data());
      if (!step.stop)
        st.pending_token = token;
      if (!more)
        return step;
    }

    const std::int32_t pending = *st.pending_token;
    const std::size_t room = Context() - slot.position;
    if (room == 0)
      return full;
    const int n = static_cast<int>(
        std::min({static_cast<std::size_t>(drafts_), room - 1,
                  max_tokens - step.selections.size()}));
    if (n == 0) {
      EvaluateOne(st, slot, pending);
      (void)emit(slot.logits.data());
      if (!step.stop)
        st.pending_token = token;
      return step;
    }

    const std::lock_guard lock(mutex_);
    slot.BeforeWrite(slot.position, slot.position + 1 + n);
    std::vector<std::int32_t> drafts;
    try {
      drafts = engine_->Verify(slot.session, pending, n, &rows_);
    } catch (...) {
      slot.logits.clear();
      slot.failed = true;
      throw;
    }
    ++step.draft_rounds;
    step.draft_tokens += static_cast<std::size_t>(n);
    int k = 0;
    st.pending_token.reset();
    while (true) {
      const bool more = emit(rows_.data() + k * engine_->vocab());
      if (step.stop)
        break;
      if (k == n || token != drafts[static_cast<std::size_t>(k)]) {
        st.pending_token = token;
        break;
      }
      ++k;
      ++step.draft_accepted_tokens;
      if (!more)
        break;
    }
    engine_->Commit(slot.session, k);
    slot.position += static_cast<std::size_t>(1 + k);
    const std::size_t stride = static_cast<std::size_t>(engine_->vocab());
    slot.logits.assign(rows_.data() + k * stride,
                       rows_.data() + (k + 1) * stride);
    return step;
  }

private:
  std::uint32_t Context() const {
    return static_cast<std::uint32_t>(engine_->context());
  }

  std::int32_t Id(TextRunnerToken token) const {
    if (token >= tokenizer_->VocabSize())
      throw std::invalid_argument("NemoChonk EXL3 token id out of range");
    return static_cast<std::int32_t>(token);
  }

  std::string PieceOf(TextRunnerToken t) const {
    const auto id = static_cast<nt::TokenId>(Id(t));
    const auto bytes = tokenizer_->TokenBytes(id);
    if (!tokenizer_->IsSpecial(id))
      return std::string(bytes);
    if (bytes == dl::kThinkOpen || bytes == dl::kThinkClose)
      return std::string(bytes);
    const auto sp = dl::StreamSpelling(bytes);
    if (sp != bytes)
      return std::string(sp);
    return {};
  }

  static void VerifyFiniteLogits(std::span<const float> row) {
    if (row.empty() || !std::isfinite(row[0]) || !std::isfinite(row[1]) ||
        !std::isfinite(row[row.size() / 2])) {
      throw std::runtime_error("NemoChonk EXL3 produced non-finite logits");
    }
  }

  void EvaluateOne(RunnerState& st, Slot& slot, std::int32_t t) const {
    const std::lock_guard lock(mutex_);
    slot.BeforeWrite(slot.position, slot.position + 1);
    st.pending_token.reset();
    try {
      (void)engine_->Append(slot.session, {&t, 1}, {}, &slot.logits);
    } catch (...) {
      slot.logits.clear();
      slot.failed = true;
      throw;
    }
    VerifyFiniteLogits(slot.logits);
    slot.position += 1;
  }

  std::shared_ptr<const v::DecodedImage> Decoded(
      std::span<const std::uint8_t> bytes) const {
    crypto::Sha256Hasher h;
    h.Update(bytes);
    const v::ImageDigest digest = h.Finish();
    return image_cache_.Decoded(digest, [&] {
      auto out = std::make_shared<v::DecodedImage>();
      out->digest = digest;
      try {
        out->image = v::DecodeImage(bytes);
      } catch (const std::exception& e) {
        throw std::invalid_argument(std::string("image decode failed: ") +
                                    e.what());
      }
      out->grid = v::PlanGrid(out->image.width, out->image.height);
      return std::shared_ptr<const v::DecodedImage>(std::move(out));
    });
  }

  void EnsureRows(ImageEntry& e) const {
    const std::lock_guard entry_lock(e.mutex);
    if (e.rows != nullptr)
      return;
    const v::ImageGrid& grid = e.image->grid;
    if ((e.rows = image_cache_.FindRows(e.image->digest)) != nullptr) {
      if (e.rows->count != grid.embeddings())
        throw std::logic_error("cached image rows mismatch");
      return;
    }
    const std::lock_guard vlock(vision_mutex_);
    const auto& img = e.image->image;
    const std::vector<float> pixels =
        v::Preprocess(img.rgb, img.width, img.height, grid);
    auto rows = std::make_shared<v::ImageRows>();
    rows->count = grid.embeddings();
    CheckHip(gufo::hip::AllocateDevice(reinterpret_cast<void**>(&rows->device),
                                       rows->bytes()),
             "image rows");
    vision_->Encode(pixels, grid, rows->device, vision_stream_);
    image_cache_.PutRows(e.image->digest, rows);
    e.rows = std::move(rows);
  }

  std::vector<InputRows> ImageInputRows(RunnerState& st, std::size_t offset,
                                        std::size_t n) const {
    std::vector<InputRows> out;
    if (!st.prompt)
      return out;
    for (const auto& e : st.prompt->images) {
      if (e->first >= offset + n || e->first + e->tokens() <= offset)
        continue;
      EnsureRows(*e);
      const auto cols = static_cast<std::size_t>(e->image->grid.cols);
      for (int r = 0; r < e->image->grid.rows; ++r) {
        const auto row = static_cast<std::size_t>(r);
        out.push_back({e->first + row * (cols + 1), cols,
                       e->rows->device + row * cols * v::kOutputWidth});
      }
    }
    return out;
  }

  std::string model_id_;
  std::unique_ptr<nt::Tokenizer> tokenizer_;
  std::unique_ptr<Engine> engine_;
  std::unique_ptr<v::VisionEncoder> vision_;
  PeftLoraCapability lora_;
  std::size_t sessions_;
  int drafts_;
  cache::Identity identity_;
  std::string vision_identity_;
  ImageTokenIds image_ids_;
  mutable v::ImageCache image_cache_;
  mutable std::mutex vision_mutex_;
  hipStream_t vision_stream_{nullptr};
  mutable std::mutex mutex_;
  mutable Engine::Logits rows_;
};

std::string InferModelId(const Pack& pack) {
  double bpw = 0.0;
  if (const auto* qc = pack.Config().find("quantization_config");
      qc && qc->is_object()) {
    if (const auto* b = qc->find("bpw"); b && b->is_number())
      bpw = b->as_double();
  }
  if (bpw > 3.10)
    return "nemochonk-exl3-3.16bpw";
  if (bpw > 2.80)
    return "nemochonk-exl3-3.02bpw";
  if (bpw > 1.50)
    return "nemochonk-exl3-2.18bpw";
  return std::string(kDefaultModelId);
}

}  // namespace

std::shared_ptr<TextModelRunner> CreateNemoChonkExl3Runner(
    const TextRunnerOptions& options, std::string* error) {
  try {
    const auto& spec = options.speculative;
    if (spec.backend != TextSpeculativeBackend::kDisabled &&
        spec.backend != TextSpeculativeBackend::kMtp) {
      throw std::invalid_argument(
          "supports only --speculative mtp or --speculative off");
    }
    if (options.session_count == 0)
      throw std::invalid_argument("at least one session is required");

    DensePrefillCacheMode cache_mode = DensePrefillCacheMode::kAuto;
    if (const auto* opt =
            FindOption<std::string>(options.provider_options,
                                    "--dense-prefill-cache")) {
      if (*opt == "auto" || opt->empty())
        cache_mode = DensePrefillCacheMode::kAuto;
      else if (*opt == "on" || *opt == "true" || *opt == "1")
        cache_mode = DensePrefillCacheMode::kOn;
      else if (*opt == "off" || *opt == "false" || *opt == "0")
        cache_mode = DensePrefillCacheMode::kOff;
      else
        throw std::invalid_argument(
            "--dense-prefill-cache must be auto, on, or off");
    }

    std::string index_file = "model.safetensors.index.json";
    if (const auto* opt =
            FindOption<std::string>(options.provider_options, "--mtp-overlay")) {
      if (*opt == "quant") {
        index_file = "model.safetensors.index.quant_mtp.json";
      } else if (*opt != "auto" && !opt->empty()) {
        throw std::invalid_argument("--mtp-overlay must be auto or quant");
      }
    }

    const std::filesystem::path model_dir(options.model_path);
    std::string why;
    auto pack_ptr = Pack::Open(model_dir, &why, index_file);
    if (!pack_ptr)
      throw std::runtime_error(why);
    std::shared_ptr<const Pack> pack(std::move(pack_ptr));

    auto tokenizer =
        nt::Tokenizer::CreateFromTekkenJson(model_dir / "tekken.json", &why);
    if (!tokenizer)
      throw std::runtime_error("tekken.json: " + why);

    const bool want_mtp =
        (!spec.off && spec.backend == TextSpeculativeBackend::kMtp);

    EngineOptions eopts;
    eopts.context = static_cast<int>(
        options.max_context ? options.max_context : kDefaultContext);
    eopts.chunk = kChunk;
    eopts.dense_prefill_cache = cache_mode;
    eopts.load_mtp = want_mtp;
    auto engine = std::make_unique<Engine>(pack, eopts);
    if (static_cast<std::size_t>(engine->vocab()) != tokenizer->VocabSize()) {
      throw std::runtime_error(
          "tokenizer and model vocabulary sizes do not match");
    }

    std::unique_ptr<v::VisionEncoder> vision;
    if (!options.vision_model_path.empty()) {
      vision = v::VisionEncoder::OpenFromGguf(options.vision_model_path, &why);
      if (!vision)
        throw std::runtime_error("mmproj: " + why);
    } else {
      // Automatically bind embedded 6 bpw EXL3 vision tower (lazy GPU upload!)
      vision = v::VisionEncoder::OpenFromPack(pack, &why);
      if (!vision && !why.empty())
        throw std::runtime_error("embedded vision tower: " + why);
    }

    const int drafts =
        (!spec.off && spec.backend == TextSpeculativeBackend::kMtp &&
         engine->has_mtp())
            ? std::clamp(static_cast<int>(spec.max_draft_tokens), 1, kMaxDrafts)
            : 0;

    return std::make_shared<Runner>(
        InferModelId(*pack), std::move(tokenizer), std::move(engine),
        std::move(vision), options.session_count, drafts,
        options.disk_cache.model_artifact_fingerprint);
  } catch (const std::exception& e) {
    if (error != nullptr)
      *error = std::string("nemochonk_exl3: ") + e.what();
    return nullptr;
  }
}

}  // namespace gufo::ext::nemochonk_exl3
