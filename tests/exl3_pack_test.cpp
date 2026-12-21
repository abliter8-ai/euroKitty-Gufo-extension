#include "exl3/pack.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "exl3/format.hpp"

namespace {

namespace exl3 = gufo::ext::nemochonk_exl3;
namespace fs = std::filesystem;

struct RawTensorSpec {
  std::string name;
  std::string dtype;
  std::vector<std::uint64_t> shape;
  std::vector<std::uint8_t> bytes;
};

void WriteText(const fs::path& p, const std::string& s) {
  std::ofstream out(p, std::ios::binary);
  out.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void WriteSafetensors(const fs::path& p,
                      const std::vector<RawTensorSpec>& specs) {
  std::string header = "{";
  std::uint64_t off = 0;
  for (std::size_t i = 0; i < specs.size(); ++i) {
    if (i > 0)
      header += ",";
    const auto& t = specs[i];
    header += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
    for (std::size_t d = 0; d < t.shape.size(); ++d) {
      if (d > 0)
        header += ",";
      header += std::to_string(t.shape[d]);
    }
    const std::uint64_t end = off + t.bytes.size();
    header += "],\"data_offsets\":[" + std::to_string(off) + "," +
              std::to_string(end) + "]}";
    off = end;
  }
  header += "}";
  while (header.size() % 8 != 0)
    header.push_back(' ');

  std::ofstream out(p, std::ios::binary);
  const std::uint64_t hlen = header.size();
  out.write(reinterpret_cast<const char*>(&hlen), 8);
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  for (const auto& t : specs) {
    out.write(reinterpret_cast<const char*>(t.bytes.data()),
              static_cast<std::streamsize>(t.bytes.size()));
  }
}

void AppendExl3Linear(std::vector<RawTensorSpec>* specs, const std::string& stem,
                      std::uint32_t in, std::uint32_t out, int k2) {
  const std::uint64_t tr_bytes =
      static_cast<std::uint64_t>(in / 16) * (out / 16) * (8 * k2) * 2;
  specs->push_back({stem + ".trellis",
                    "I16",
                    {in / 16, out / 16, static_cast<std::uint64_t>(8 * k2)},
                    std::vector<std::uint8_t>(tr_bytes, 0x11)});
  specs->push_back({stem + ".suh",
                    "F16",
                    {in},
                    std::vector<std::uint8_t>(in * 2, 0x3C)});
  specs->push_back({stem + ".svh",
                    "F16",
                    {out},
                    std::vector<std::uint8_t>(out * 2, 0x3C)});
  std::vector<std::uint8_t> mul1(4);
  const std::uint32_t code = exl3::kMul1;
  std::memcpy(mul1.data(), &code, 4);
  specs->push_back({stem + ".mul1", "I32", {1}, std::move(mul1)});
}

void Require(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "exl3_pack_test FAIL: %s\n", msg);
    std::exit(1);
  }
}

}  // namespace

int main() {
  const fs::path root =
      fs::temp_directory_path() / "nemochonk_exl3_pack_test_dir";
  fs::remove_all(root);
  fs::create_directories(root);

  const std::string valid_cfg = R"({
    "model_type": "nemochonk",
    "architectures": ["NemoChonkForConditionalGeneration"],
    "quantization_config": {
      "quant_method": "exl3",
      "codebook": "mul1"
    },
    "text_config": {
      "hidden_size": 3072,
      "num_hidden_layers": 40
    }
  })";
  WriteText(root / "config.json", valid_cfg);

  // Missing tekken.json -> IsNemoChonkExl3Pack must reject.
  Require(!exl3::IsNemoChonkExl3Pack(root), "rejected when tekken.json missing");
  WriteText(root / "tekken.json", "{}");
  // Missing safetensors -> reject.
  Require(!exl3::IsNemoChonkExl3Pack(root),
          "rejected when safetensors missing");

  // Shard 1 holds:
  // - 2.5 bpw (k2=5) expert w1
  // - 3.5 bpw (k2=7) expert w2
  // - quantized EXL3 mtp.fc (which must be shadowed when overlay index is active!)
  std::vector<RawTensorSpec> shard1;
  AppendExl3Linear(&shard1, "expert0.w1", 128, 256, 5);
  AppendExl3Linear(&shard1, "expert0.w2", 256, 128, 7);
  AppendExl3Linear(&shard1, "mtp.fc", 256, 128, 6);
  WriteSafetensors(root / "model-00001-of-00001.safetensors", shard1);

  // Overlay shard holds calibrated BF16 mtp.fc.weight [128, 256].
  std::vector<RawTensorSpec> overlay;
  overlay.push_back({"mtp.fc.weight",
                     "BF16",
                     {128, 256},
                     std::vector<std::uint8_t>(128 * 256 * 2, 0x3F)});
  WriteSafetensors(root / "mtp-s125-bf16-overlay.safetensors", overlay);

  // Default index maps mtp.fc.weight to overlay shard (shadowing shard1's mtp.fc.*).
  WriteText(root / "model.safetensors.index.json", R"({
    "weight_map": {
      "expert0.w1.trellis": "model-00001-of-00001.safetensors",
      "expert0.w1.suh": "model-00001-of-00001.safetensors",
      "expert0.w1.svh": "model-00001-of-00001.safetensors",
      "expert0.w1.mul1": "model-00001-of-00001.safetensors",
      "expert0.w2.trellis": "model-00001-of-00001.safetensors",
      "expert0.w2.suh": "model-00001-of-00001.safetensors",
      "expert0.w2.svh": "model-00001-of-00001.safetensors",
      "expert0.w2.mul1": "model-00001-of-00001.safetensors",
      "mtp.fc.weight": "mtp-s125-bf16-overlay.safetensors"
    }
  })");

  WriteText(root / "model.safetensors.index.quant_mtp.json", R"({
    "weight_map": {
      "expert0.w1.trellis": "model-00001-of-00001.safetensors",
      "expert0.w1.suh": "model-00001-of-00001.safetensors",
      "expert0.w1.svh": "model-00001-of-00001.safetensors",
      "expert0.w1.mul1": "model-00001-of-00001.safetensors",
      "expert0.w2.trellis": "model-00001-of-00001.safetensors",
      "expert0.w2.suh": "model-00001-of-00001.safetensors",
      "expert0.w2.svh": "model-00001-of-00001.safetensors",
      "expert0.w2.mul1": "model-00001-of-00001.safetensors",
      "mtp.fc.trellis": "model-00001-of-00001.safetensors",
      "mtp.fc.suh": "model-00001-of-00001.safetensors",
      "mtp.fc.svh": "model-00001-of-00001.safetensors",
      "mtp.fc.mul1": "model-00001-of-00001.safetensors"
    }
  })");

  Require(exl3::IsNemoChonkExl3Pack(root), "valid NemoChonk EXL3 directory");

  std::string err;
  auto pack = exl3::Pack::Open(root, &err);
  Require(pack != nullptr, err.c_str());
  Require(pack->Identity().size() == 64, "SHA-256 hex identity");

  exl3::PackLinearView v{};
  Require(pack->FindLinear("expert0.w1", 128, 256, &v, &err), err.c_str());
  Require(v.is_exl3 && v.k2 == 5, "resolved 2.5 bpw k2=5");

  Require(pack->FindLinear("expert0.w2", 256, 128, &v, &err), err.c_str());
  Require(v.is_exl3 && v.k2 == 7, "resolved 3.5 bpw k2=7");

  Require(pack->FindLinear("mtp.fc", 256, 128, &v, &err), err.c_str());
  Require(!v.is_exl3 && v.weight != nullptr &&
              v.weight->dtype == exl3::DType::kBF16,
          "default index selected s125 BF16 MTP overlay without collision");

  auto qpack =
      exl3::Pack::Open(root, &err, "model.safetensors.index.quant_mtp.json");
  Require(qpack != nullptr, err.c_str());
  Require(qpack->FindLinear("mtp.fc", 256, 128, &v, &err), err.c_str());
  Require(v.is_exl3 && v.k2 == 6, "quant_mtp index selected 3.0 bpw EXL3 MTP");

  // Negative probes: unquantized BF16 config and wrong model_type must reject.
  WriteText(root / "config.json", R"({"model_type": "nemochonk"})");
  Require(!exl3::IsNemoChonkExl3Pack(root), "rejected unquantized BF16 config");

  WriteText(
      root / "config.json",
      R"({"model_type": "qwen3_next", "quantization_config": {"quant_method": "exl3"}})");
  Require(!exl3::IsNemoChonkExl3Pack(root), "rejected non-nemochonk model_type");

  fs::remove_all(root);
  std::printf("exl3_pack_test PASS\n");
  return 0;
}
