// NemoChonk (Tekken) byte-level rank BPE tokenizer loaded directly from
// `tekken.json` (zero GGUF dependency).
//
// Adapted from Gufo's `nemochonk_nano` text frontend (MIT, Copyright 2026 gufo
// contributors).
#ifndef NEMOCHONK_EXL3_TEXT_TOKENIZER_HPP_
#define NEMOCHONK_EXL3_TEXT_TOKENIZER_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gufo::ext::nemochonk_exl3::text {

using TokenId = std::uint32_t;
inline constexpr TokenId kInvalidToken = 0xFFFFFFFFu;

class Tokenizer {
public:
  /// Loads a Tekken tokenizer from `<model_dir>/tekken.json`. Returns null and
  /// populates `*error` on malformed files.
  [[nodiscard]] static std::unique_ptr<Tokenizer> CreateFromTekkenJson(
      const std::filesystem::path& path, std::string* error = nullptr);

  /// Text to token IDs. With `parse_special`, control-token spellings in `text`
  /// (leftmost, longest) emit their special token IDs; otherwise they encode as
  /// ordinary text bytes.
  [[nodiscard]] std::vector<TokenId> Encode(std::string_view text,
                                            bool parse_special = true) const;
  void Encode(std::string_view text, bool parse_special,
              std::vector<TokenId>* out) const;
  void EncodeOrdinary(std::string_view text, std::vector<TokenId>* out) const;

  [[nodiscard]] std::string Decode(std::span<const TokenId> ids) const;
  void DecodeTo(std::span<const TokenId> ids, std::string* out) const;
  [[nodiscard]] std::string_view TokenBytes(TokenId id) const;

  [[nodiscard]] std::size_t VocabSize() const { return bytes_.size(); }
  [[nodiscard]] bool IsSpecial(TokenId id) const {
    return id < is_special_.size() && is_special_[id] != 0;
  }
  [[nodiscard]] std::optional<TokenId> FindSpecial(std::string_view text) const;
  [[nodiscard]] std::optional<TokenId> FindToken(std::string_view bytes) const;
  [[nodiscard]] TokenId eos_id() const { return eos_; }
  [[nodiscard]] TokenId pad_id() const { return pad_; }
  [[nodiscard]] bool IsStop(TokenId id) const { return id == eos_; }
  [[nodiscard]] const std::vector<std::pair<std::string, TokenId>>& Specials()
      const {
    return specials_;
  }

private:
  Tokenizer() = default;
  void BpePiece(std::string_view piece, std::vector<TokenId>* out) const;

  std::vector<std::string> bytes_;
  std::vector<std::uint8_t> is_special_;
  std::unordered_map<std::string, TokenId> token_to_id_;
  std::vector<std::pair<std::string, TokenId>> specials_;
  bool special_first_byte_[256]{};
  TokenId byte_token_[256]{};
  TokenId eos_{kInvalidToken};
  TokenId pad_{kInvalidToken};
};

class StreamDecoder {
public:
  explicit StreamDecoder(const Tokenizer& tok) : tok_(&tok) {}
  std::string Push(TokenId id);
  std::string Flush();
  void Reset() { pending_.clear(); }

private:
  const Tokenizer* tok_;
  std::string pending_;
};

[[nodiscard]] std::size_t IncompleteUtf8Tail(std::string_view s);

}  // namespace gufo::ext::nemochonk_exl3::text

#endif  // NEMOCHONK_EXL3_TEXT_TOKENIZER_HPP_
