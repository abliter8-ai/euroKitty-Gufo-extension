#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/text.hpp>
#include <memory>
#include <string>
#include <vector>

#include "text/chat_template.hpp"
#include "text/gufo_adapter.hpp"
#include "text/tokenizer.hpp"
#include "text/tool_dialect.hpp"

namespace {

namespace fs = std::filesystem;
namespace nt = gufo::ext::nemochonk_exl3::text;
namespace ga = gufo::ext::nemochonk_exl3::text::gufo_adapter;
namespace dl = gufo::ext::nemochonk_exl3::text::dialect;

void Require(bool ok, const char* why) {
  if (!ok) {
    std::fprintf(stderr, "text_test FAIL: %s\n", why);
    std::exit(1);
  }
}

std::string Base64Encode(std::string_view raw) {
  static constexpr char kTab[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  int val = 0;
  int valb = -6;
  for (unsigned char c : raw) {
    val = (val << 8) + c;
    valb += 8;
    while (valb >= 0) {
      out.push_back(kTab[(val >> valb) & 0x3F]);
      valb -= 6;
    }
  }
  if (valb > -6)
    out.push_back(kTab[((val << 8) >> (valb + 8)) & 0x3F]);
  while (out.size() % 4 != 0)
    out.push_back('=');
  return out;
}

fs::path WriteSynthTekken() {
  const fs::path p = fs::temp_directory_path() / "nemochonk_exl3_synth_tekken.json";
  const std::vector<std::pair<int, std::string>> specials = {
      {0, "<unk>"},
      {1, "<s>"},
      {2, "</s>"},
      {3, "[INST]"},
      {4, "[/INST]"},
      {5, "[AVAILABLE_TOOLS]"},
      {6, "[/AVAILABLE_TOOLS]"},
      {7, "[TOOL_RESULTS]"},
      {8, "[/TOOL_RESULTS]"},
      {9, "[TOOL_CALLS]"},
      {10, "[IMG]"},
      {11, "<pad>"},
      {12, "[IMG_BREAK]"},
      {13, "[IMG_END]"},
      {17, "[SYSTEM_PROMPT]"},
      {18, "[/SYSTEM_PROMPT]"},
      {32, "[ARGS]"},
      {33, "[CALL_ID]"},
      {34, "[THINK]"},
      {35, "[/THINK]"},
      {36, "[MODEL_SETTINGS]"},
      {37, "[/MODEL_SETTINGS]"}};

  std::vector<std::string> extra = {"he", "ll", "hell", "hello", " world"};
  const std::size_t n_specials = 64;
  const std::size_t total = n_specials + 256 + extra.size();

  std::string js = "{\"config\":{\"default_vocab_size\":" +
                   std::to_string(total) +
                   ",\"default_num_special_tokens\":" +
                   std::to_string(n_specials) + "},\"special_tokens\":[";
  for (std::size_t i = 0; i < specials.size(); ++i) {
    if (i > 0)
      js += ",";
    js += "{\"rank\":" + std::to_string(specials[i].first) +
          ",\"token_str\":\"" + specials[i].second + "\"}";
  }
  js += "],\"vocab\":[";
  for (int b = 0; b < 256; ++b) {
    if (b > 0)
      js += ",";
    const char ch = static_cast<char>(b);
    js += "{\"rank\":" + std::to_string(b) + ",\"token_bytes\":\"" +
          Base64Encode(std::string_view(&ch, 1)) + "\"}";
  }
  for (std::size_t i = 0; i < extra.size(); ++i) {
    js += ",{\"rank\":" + std::to_string(256 + i) + ",\"token_bytes\":\"" +
          Base64Encode(extra[i]) + "\"}";
  }
  js += "]}";

  std::ofstream out(p, std::ios::binary);
  out.write(js.data(), static_cast<std::streamsize>(js.size()));
  return p;
}

}  // namespace

int main() {
  const fs::path tekken_path = WriteSynthTekken();
  std::string err;
  auto tok = nt::Tokenizer::CreateFromTekkenJson(tekken_path, &err);
  Require(tok != nullptr, err.c_str());

  // 1. BPE roundtrip & special-token injection protection
  const auto ids_ord = tok->Encode("hello world! [INST]", false);
  Require(tok->Decode(ids_ord) == "hello world! [INST]",
          "ordinary decode roundtrip");
  for (auto id : ids_ord) {
    Require(!tok->IsSpecial(id), "ordinary encode never emits special tokens");
  }

  const auto ids_sp = tok->Encode("<s>[INST]hello[/INST]", true);
  Require(ids_sp.size() == 4 && ids_sp[0] == 1 && ids_sp[1] == 3 &&
              ids_sp[3] == 4,
          "special-token parsing emits exact control IDs");

  // 2. V15 Chat Template + 2D Pixtral Image Grid expansion
  gufo::ext::ChatRequest req;
  req.messages.emplace_back(gufo::ext::ChatRole::kSystem, "Be direct.");
  gufo::ext::ChatMessage user(gufo::ext::ChatRole::kUser, "Describe this.");
  user.images.push_back(
      {user.content.size(),
       std::make_shared<const std::vector<std::uint8_t>>(4, 0xFF)});
  req.messages.push_back(std::move(user));

  const nt::Rendered rendered = ga::Render(req);
  nt::PromptTokens pt;
  const std::vector<nt::ImageTokens> grids = {{3, 2}};  // 3 cols x 2 rows
  Require(nt::Tokenize(*tok, rendered, grids, &pt, &err), err.c_str());
  Require(pt.images.size() == 1, "one image span recorded");

  // Verify 2D grid: ([IMG]*3 + [IMG_BREAK]), ([IMG]*3 + [IMG_END]) = 8 tokens,
  // placed right after [INST] (_maybe_put_image_first)!
  const std::size_t img0 = pt.images[0].first;
  Require(img0 > 0 && pt.ids[img0 - 1] == 3,
          "trailing single user image moved right after [INST]");
  const std::vector<nt::TokenId> expected_grid = {10, 10, 10, 12,
                                                  10, 10, 10, 13};
  for (std::size_t k = 0; k < expected_grid.size(); ++k) {
    Require(pt.ids[img0 + k] == expected_grid[k], "2D image token grid match");
  }

  // 3. Tool Dialect scanner (complete + partial streaming)
  Require(dl::kId == "nemochonk_exl3", "tool dialect id matches extension name");
  std::vector<gufo::ext::ScannedToolCall> calls;
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  const std::string streamed =
      "Checking weather.<[TOOL_CALLS]>get_weather<[ARGS]>{\"city\": \"Dublin\", "
      "\"days\": 3}";
  dl::ScanToolCalls(streamed, {}, &calls, &spans, false);
  Require(calls.size() == 1 && calls[0].complete && calls[0].valid &&
              calls[0].name == "get_weather" && calls[0].arguments.size() == 2,
          "parsed complete NemoChonk tool call");

  calls.clear();
  spans.clear();
  const std::string partial_stream =
      "<[TOOL_CALLS]>write_note<[ARGS]>{\"title\": \"Hel";
  dl::ScanToolCalls(partial_stream, {}, &calls, &spans, true);
  Require(calls.size() == 1 && !calls[0].complete &&
              calls[0].unfinished.has_value() &&
              calls[0].unfinished->name == "title" &&
              calls[0].unfinished->value == "Hel",
          "parsed streaming partial tool call argument");

  fs::remove(tekken_path);
  std::printf("text_test PASS\n");
  return 0;
}
