#include "exl3/pack.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <gufo/ext/platform/fs.hpp>
#include <gufo/ext/sha256.hpp>
#include <set>
#include <sstream>
#include <system_error>
#if defined(__linux__) || defined(__unix__)
#include <sys/mman.h>
#endif

#include "exl3/format.hpp"

namespace gufo::ext::nemochonk_exl3 {
namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr)
    *error = std::move(message);
}

std::string ReadFile(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return {};
  std::ostringstream s;
  s << in.rdbuf();
  return s.str();
}

bool ParseDType(const std::string& name, DType* out, std::size_t* bytes) {
  static constexpr struct {
    std::string_view name;
    DType dtype;
    std::size_t bytes;
  } kTypes[] = {{"F16", DType::kF16, 2},   {"BF16", DType::kBF16, 2},
                {"F32", DType::kF32, 4},   {"I16", DType::kI16, 2},
                {"I32", DType::kI32, 4},   {"I64", DType::kI64, 8},
                {"U8", DType::kU8, 1},     {"I8", DType::kI8, 1}};
  for (const auto& t : kTypes) {
    if (t.name == name) {
      *out = t.dtype;
      *bytes = t.bytes;
      return true;
    }
  }
  return false;
}

constexpr std::uint64_t kSampleBytes = 64;

bool HasNemoChonkIdentity(const json::Value& config) {
  if (config.member_str("model_type") == "nemochonk")
    return true;
  if (const json::Value* arch = config.find("architectures");
      arch != nullptr && arch->is_array()) {
    for (const auto& item : arch->items()) {
      if (item.is_string() &&
          item.str() == "NemoChonkForConditionalGeneration")
        return true;
    }
  }
  return false;
}

}  // namespace

std::unique_ptr<Pack> Pack::Open(const std::filesystem::path& directory,
                                 std::string* error,
                                 std::string_view index_filename) {
  std::unique_ptr<Pack> pack(new Pack());
  pack->directory_ = directory;
  const std::string config_text = ReadFile(directory / "config.json");
  if (config_text.empty()) {
    SetError(error,
             "EXL3 checkpoint has no config.json: " + directory.string());
    return nullptr;
  }
  try {
    pack->config_ = json::parse(config_text);
  } catch (const std::exception& e) {
    SetError(error, std::string("invalid config.json: ") + e.what());
    return nullptr;
  }

  std::unordered_map<std::string, std::string> weight_map;
  bool use_weight_map = false;
  std::vector<std::filesystem::path> files;

  const auto index_path = directory / std::filesystem::path(index_filename);
  std::error_code ec;
  if (!index_filename.empty() &&
      std::filesystem::is_regular_file(index_path, ec)) {
    const std::string idx_text = ReadFile(index_path);
    if (idx_text.empty()) {
      SetError(error, "cannot read " + index_path.string());
      return nullptr;
    }
    json::Value idx_json;
    try {
      idx_json = json::parse(idx_text);
    } catch (const std::exception& e) {
      SetError(error,
               "invalid " + index_path.string() + ": " + std::string(e.what()));
      return nullptr;
    }
    const json::Value* wm = idx_json.find("weight_map");
    if (wm == nullptr || !wm->is_object() || wm->size() == 0) {
      SetError(error, "missing weight_map in " + index_path.string());
      return nullptr;
    }
    use_weight_map = true;
    std::set<std::string> unique_shards;
    for (const auto& [tensor_name, shard_val] : wm->members()) {
      if (!shard_val.is_string()) {
        SetError(error, "non-string shard in weight_map for " + tensor_name);
        return nullptr;
      }
      const std::string shard = shard_val.str();
      if (shard.find("..") != std::string::npos || shard.starts_with('/')) {
        SetError(error, "unsafe shard path in weight_map: " + shard);
        return nullptr;
      }
      weight_map.emplace(tensor_name, shard);
      unique_shards.insert(shard);
    }
    for (const auto& shard : unique_shards)
      files.push_back(directory / shard);
  } else {
    for (const auto& entry : std::filesystem::directory_iterator(directory, ec)) {
      if (entry.is_regular_file(ec) &&
          entry.path().extension() == ".safetensors") {
        files.push_back(entry.path());
      }
    }
    if (ec || files.empty()) {
      SetError(error, "EXL3 checkpoint has no safetensors files: " +
                          directory.string());
      return nullptr;
    }
    std::sort(files.begin(), files.end());
  }

  crypto::Sha256Hasher identity;
  identity.Update({reinterpret_cast<const std::uint8_t*>(config_text.data()),
                   config_text.size()});
  pack->files_.reserve(files.size());
  for (const auto& path : files) {
    if (!pack->AddFile(path, use_weight_map ? &weight_map : nullptr, error))
      return nullptr;
    const auto& mapped = pack->files_.back();
    std::uint64_t header = 0;
    std::memcpy(&header, mapped.data(), sizeof(header));
    identity.Update({mapped.data(), static_cast<std::size_t>(8 + header)});
  }

  if (use_weight_map && pack->tensors_.size() != weight_map.size()) {
    for (const auto& [expected_name, expected_shard] : weight_map) {
      bool found = false;
      for (const auto& t : pack->tensors_) {
        if (t.name == expected_name) {
          found = true;
          break;
        }
      }
      if (!found) {
        SetError(error, "tensor " + expected_name + " listed in index missing from " +
                            expected_shard);
        return nullptr;
      }
    }
  }

  std::vector<std::uint8_t> sample(2 * kSampleBytes);
  for (const PackTensor& t : pack->tensors_) {
    const std::uint64_t n = std::min<std::uint64_t>(kSampleBytes, t.size_bytes);
    if (n == 0)
      continue;
    const auto file = pack->files_[t.file].PlatformHandle();
    std::error_code read_error;
    const std::size_t head =
        platform::ReadAt(file, t.file_offset, sample.data(), n, read_error);
    const std::size_t tail =
        platform::ReadAt(file, t.file_offset + t.size_bytes - n,
                         sample.data() + n, n, read_error);
    if (head != n || tail != n) {
      SetError(error, "cannot read EXL3 tensor " + t.name);
      return nullptr;
    }
    identity.Update({sample.data(), static_cast<std::size_t>(2 * n)});
  }
  pack->identity_ = identity.FinishHex();
  pack->index_.reserve(pack->tensors_.size());
  for (std::size_t i = 0; i < pack->tensors_.size(); ++i) {
    if (!pack->index_.emplace(pack->tensors_[i].name, i).second) {
      SetError(error, "duplicate EXL3 tensor " + pack->tensors_[i].name);
      return nullptr;
    }
  }
  return pack;
}

bool Pack::AddFile(
    const std::filesystem::path& path,
    const std::unordered_map<std::string, std::string>* allow_in_shard,
    std::string* error) {
  std::string map_error;
  auto mapped = platform::ReadOnlyMappedFile::Open(path, &map_error);
  if (!mapped.valid()) {
    SetError(error, "cannot map " + path.string() + ": " + map_error);
    return false;
  }
  if (mapped.size() < 8) {
    SetError(error, "truncated safetensors file " + path.string());
    return false;
  }
  std::uint64_t header = 0;
  std::memcpy(&header, mapped.data(), sizeof(header));
  if (header > mapped.size() - 8 || header > (std::uint64_t{1} << 30)) {
    SetError(error, "invalid safetensors header in " + path.string());
    return false;
  }
  json::Value meta;
  try {
    meta = json::parse(std::string_view(
        reinterpret_cast<const char*>(mapped.data()) + 8, header));
  } catch (const std::exception& e) {
    SetError(error, "invalid safetensors header in " + path.string() + ": " +
                        e.what());
    return false;
  }
  const std::string shard_name = path.filename().string();
  const auto file = static_cast<std::uint32_t>(files_.size());
  const std::uint64_t data_start = 8 + header;
  tensors_.reserve(tensors_.size() + meta.size());
  for (const auto& [name, value] : meta.members()) {
    if (name == "__metadata__")
      continue;
    if (allow_in_shard != nullptr) {
      const auto it = allow_in_shard->find(name);
      if (it == allow_in_shard->end() || it->second != shard_name)
        continue;
    }
    PackTensor t;
    t.name = name;
    std::size_t element_bytes = 0;
    if (!ParseDType(value.member_str("dtype"), &t.dtype, &element_bytes)) {
      SetError(error, "unsupported dtype of " + name);
      return false;
    }
    const json::Value* shape = value.find("shape");
    const json::Value* offsets = value.find("data_offsets");
    if (shape == nullptr || offsets == nullptr || offsets->size() != 2) {
      SetError(error, "incomplete safetensors entry " + name);
      return false;
    }
    for (const auto& d : shape->items())
      t.shape.push_back(d.as_size());
    const std::uint64_t begin = offsets->items()[0].as_size();
    const std::uint64_t end = offsets->items()[1].as_size();
    std::uint64_t bytes = 0;
    if (end < begin || end > mapped.size() - data_start ||
        !t.CheckedBytes(element_bytes, &bytes) || end - begin != bytes) {
      SetError(error, "safetensors entry out of range: " + name);
      return false;
    }
    t.size_bytes = end - begin;
    t.file = file;
    t.file_offset = data_start + begin;
    t.data = mapped.data() + t.file_offset;
    tensors_.push_back(std::move(t));
  }
  files_.push_back(std::move(mapped));
  return true;
}

const PackTensor* Pack::Find(std::string_view name) const noexcept {
  const auto it = index_.find(name);
  return it == index_.end() ? nullptr : &tensors_[it->second];
}

bool Pack::FindLinear(std::string_view stem, std::uint32_t expected_in,
                      std::uint32_t expected_out, PackLinearView* out,
                      std::string* error) const {
  const std::string s(stem);
  const PackTensor* tr = Find(s + ".trellis");
  if (tr != nullptr) {
    const PackTensor* suh = Find(s + ".suh");
    const PackTensor* svh = Find(s + ".svh");
    const PackTensor* mul1 = Find(s + ".mul1");
    if (suh == nullptr || svh == nullptr) {
      SetError(error, "EXL3 linear missing suh/svh: " + s);
      return false;
    }
    if (mul1 != nullptr) {
      if (mul1->dtype != DType::kI32 || mul1->size_bytes != 4) {
        SetError(error, "invalid mul1 marker on " + s);
        return false;
      }
      std::uint32_t marker = 0;
      std::memcpy(&marker, mul1->data, 4);
      if (marker != 0U && marker != kMul1) {
        SetError(error, "unexpected mul1 codebook marker on " + s);
        return false;
      }
    }
    if (tr->dtype != DType::kI16 || tr->shape.size() != 3 ||
        tr->shape[0] * 16 != expected_in ||
        tr->shape[1] * 16 != expected_out || tr->shape[2] % 8 != 0) {
      SetError(error, "invalid EXL3 trellis shape on " + s);
      return false;
    }
    const int k2 = static_cast<int>(tr->shape[2] / 8);
    if (!IsValidK2(k2)) {
      SetError(error, "unsupported EXL3 bitrate k2=" + std::to_string(k2) +
                          " on " + s);
      return false;
    }
    if (suh->dtype != DType::kF16 || suh->Elements() != expected_in ||
        svh->dtype != DType::kF16 || svh->Elements() != expected_out) {
      SetError(error, "invalid EXL3 suh/svh shape on " + s);
      return false;
    }
    *out = PackLinearView{.is_exl3 = true,
                          .k2 = k2,
                          .in = expected_in,
                          .out = expected_out,
                          .trellis = tr,
                          .suh = suh,
                          .svh = svh,
                          .weight = nullptr};
    return true;
  }

  const PackTensor* w = Find(s + ".weight");
  if (w == nullptr) {
    SetError(error, "missing linear tensor: " + s);
    return false;
  }
  if ((w->dtype != DType::kBF16 && w->dtype != DType::kF16) ||
      w->shape.size() != 2 || w->shape[0] != expected_out ||
      w->shape[1] != expected_in) {
    SetError(error, "invalid BF16/F16 weight shape on " + s);
    return false;
  }
  *out = PackLinearView{.is_exl3 = false,
                        .k2 = 0,
                        .in = expected_in,
                        .out = expected_out,
                        .trellis = nullptr,
                        .suh = nullptr,
                        .svh = nullptr,
                        .weight = w};
  return true;
}

const json::Value& Pack::TextConfig() const noexcept {
  const json::Value* text = config_.find("text_config");
  return text != nullptr && text->is_object() ? *text : config_;
}

void Pack::ReleasePageCache() const noexcept {
#if defined(__linux__) || defined(__unix__)
  for (const auto& f : files_) {
    if (f.valid() && f.size() > 0) {
      (void)::posix_madvise(const_cast<std::uint8_t*>(f.data()), f.size(),
                            POSIX_MADV_DONTNEED);
    }
  }
#endif
}

bool IsNemoChonkExl3Pack(const std::filesystem::path& directory) {
  std::error_code ec;
  if (!std::filesystem::is_directory(directory, ec))
    return false;
  if (!std::filesystem::is_regular_file(directory / "tekken.json", ec))
    return false;
  const std::string text = ReadFile(directory / "config.json");
  if (text.empty())
    return false;
  try {
    const auto config = json::parse(text);
    if (!HasNemoChonkIdentity(config))
      return false;
    const json::Value* quant = config.find("quantization_config");
    if (quant == nullptr || !quant->is_object() ||
        quant->member_str("quant_method") != "exl3") {
      return false;
    }
    const std::string cb = quant->member_str("codebook");
    if (!cb.empty() && cb != "mul1")
      return false;
    bool has_st = false;
    for (const auto& entry : std::filesystem::directory_iterator(directory, ec)) {
      if (entry.is_regular_file(ec) &&
          entry.path().extension() == ".safetensors") {
        has_st = true;
        break;
      }
    }
    return !ec && has_st;
  } catch (const std::exception&) {
    return false;
  }
}

}  // namespace gufo::ext::nemochonk_exl3
