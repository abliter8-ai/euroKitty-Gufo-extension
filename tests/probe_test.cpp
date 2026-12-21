#include "probe.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

namespace fs = std::filesystem;
namespace nx = gufo::ext::nemochonk_exl3;

void Write(const fs::path& p, const std::string& s) {
  std::ofstream out(p, std::ios::binary);
  out.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void Require(bool cond, const char* why) {
  if (!cond) {
    std::fprintf(stderr, "probe_test FAIL: %s\n", why);
    std::exit(1);
  }
}

}  // namespace

int main() {
  const fs::path dir = fs::temp_directory_path() / "nemochonk_exl3_probe_test";
  fs::remove_all(dir);
  fs::create_directories(dir);

  Require(!nx::ProbeNemoChonkExl3(""), "empty path rejected");
  Require(!nx::ProbeNemoChonkExl3(dir.string()), "empty directory rejected");

  Write(dir / "tekken.json", "{}");
  Write(dir / "model.safetensors", "stub");

  // 1. Rejects unquantized BF16 NemoChonk directory
  Write(dir / "config.json", R"({
    "model_type": "nemochonk",
    "architectures": ["NemoChonkForConditionalGeneration"]
  })");
  Require(!nx::ProbeNemoChonkExl3(dir.string()),
          "unquantized BF16 checkpoint rejected");

  // 2. Rejects non-mul1 codebook
  Write(dir / "config.json", R"({
    "model_type": "nemochonk",
    "quantization_config": {"quant_method": "exl3", "codebook": "mcg"}
  })");
  Require(!nx::ProbeNemoChonkExl3(dir.string()), "non-mul1 codebook rejected");

  // 3. Rejects non-NemoChonk EXL3 directory
  Write(dir / "config.json", R"({
    "model_type": "qwen4_exp",
    "quantization_config": {"quant_method": "exl3", "codebook": "mul1"}
  })");
  Require(!nx::ProbeNemoChonkExl3(dir.string()),
          "other model_type EXL3 rejected");

  // 4. Accepts valid NemoChonk EXL3 mul1 directory
  Write(dir / "config.json", R"({
    "model_type": "nemochonk",
    "architectures": ["NemoChonkForConditionalGeneration"],
    "quantization_config": {"quant_method": "exl3", "codebook": "mul1"}
  })");
  Require(nx::ProbeNemoChonkExl3(dir.string()),
          "valid NemoChonk EXL3 mul1 accepted");

  // 5. Rejects single file path (e.g. GGUF)
  Write(dir / "dummy.gguf", "GGUF");
  Require(!nx::ProbeNemoChonkExl3((dir / "dummy.gguf").string()),
          "regular file rejected");

  fs::remove_all(dir);
  std::printf("probe_test PASS\n");
  return 0;
}
