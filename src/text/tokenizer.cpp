#include "text/tokenizer.hpp"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <queue>

#include "text/json.hpp"
#include "text/pretokenizer.hpp"

namespace gufo::ext::nemochonk_exl3::text {
namespace {

bool Base64Decode(std::string_view s, std::string* out) {
  out->clear();
  out->reserve(s.size() * 3 / 4);
  std::uint32_t acc = 0;
  int bits = 0;
  for (const char c : s) {
    if (c == '=')
      break;
    const int v = (c >= 'A' && c <= 'Z')   ? (c - 'A')
                  : (c >= 'a' && c <= 'z') ? (c - 'a' + 26)
                  : (c >= '0' && c <= '9') ? (c - '0' + 52)
                  : (c == '+')             ? 62
                  : (c == '/')             ? 63
                                           : -1;
    if (v < 0)
      return false;
    acc = (acc << 6) | static_cast<std::uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out->push_back(static_cast<char>((acc >> bits) & 0xFFU));
    }
  }
  return true;
}

bool ReadIndex(const json::Value* obj, const char* key, std::size_t* out) {
  if (obj == nullptr || !obj->IsObject())
    return false;
  const json::Value* v = obj->Find(key);
  if (v == nullptr)
    return false;
  try {
    std::size_t pos = 0;
    const std::string& s = v->str();
    if (s.empty())
      return false;
    *out = std::stoull(s, &pos);
    return pos == s.size();
  } catch (...) {
    return false;
  }
}

}  // namespace

std::unique_ptr<Tokenizer> Tokenizer::CreateFromTekkenJson(
    const std::filesystem::path& path, std::string* error) {
  const auto fail = [&](std::string msg) -> std::unique_ptr<Tokenizer> {
    if (error != nullptr)
      *error = std::move(msg);
    return nullptr;
  };
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return fail("cannot open " + path.string());
  const std::string raw{std::istreambuf_iterator<char>(in), {}};
  json::Value root;
  std::string jerr;
  if (!json::Parse(raw, &root, &jerr) || !root.IsObject())
    return fail("invalid JSON in " + path.string() + ": " + jerr);

  const json::Value* cfg = root.Find("config");
  const json::Value* vocab = root.Find("vocab");
  const json::Value* special = root.Find("special_tokens");
  std::size_t n = 0;
  std::size_t n_specials = 0;
  if (!ReadIndex(cfg, "default_vocab_size", &n) ||
      !ReadIndex(cfg, "default_num_special_tokens", &n_specials)) {
    return fail("tekken.json missing default_vocab_size or default_num_special_tokens");
  }
  if (vocab == nullptr || !vocab->IsArray() || special == nullptr ||
      !special->IsArray() || n <= n_specials ||
      vocab->items().size() + n_specials < n ||
      special->items().size() > n_specials) {
    return fail("unexpected tekken.json vocabulary layout");
  }

  std::unique_ptr<Tokenizer> t(new Tokenizer());
  t->bytes_.resize(n);
  t->is_special_.assign(n, 0);
  t->token_to_id_.reserve(n * 2);
  std::fill(std::begin(t->byte_token_), std::end(t->byte_token_),
            kInvalidToken);

  for (std::size_t i = 0; i < n_specials; ++i)
    t->is_special_[i] = 1;

  for (const auto& st : special->items()) {
    std::size_t rank = 0;
    const json::Value* ts = st.IsObject() ? st.Find("token_str") : nullptr;
    if (!ReadIndex(&st, "rank", &rank) || rank >= n_specials || ts == nullptr ||
        !ts->IsString()) {
      return fail("invalid special_tokens entry in tekken.json");
    }
    t->bytes_[rank] = ts->str();
    if (!ts->str().empty()) {
      t->specials_.emplace_back(ts->str(), static_cast<TokenId>(rank));
      t->special_first_byte_[static_cast<unsigned char>(ts->str()[0])] = true;
    }
  }
  std::stable_sort(t->specials_.begin(), t->specials_.end(),
                   [](const auto& a, const auto& b) {
                     return a.first.size() > b.first.size();
                   });

  std::string decoded;
  for (std::size_t i = 0; i + n_specials < n; ++i) {
    const auto& entry = vocab->items()[i];
    std::size_t rank = 0;
    const json::Value* tb =
        entry.IsObject() ? entry.Find("token_bytes") : nullptr;
    if (!ReadIndex(&entry, "rank", &rank) || rank != i || tb == nullptr ||
        !tb->IsString() || !Base64Decode(tb->str(), &decoded)) {
      return fail("invalid vocab entry at rank " + std::to_string(i));
    }
    const auto id = static_cast<TokenId>(n_specials + i);
    t->bytes_[id] = decoded;
    t->token_to_id_.emplace(t->bytes_[id], id);
    if (decoded.size() == 1) {
      t->byte_token_[static_cast<unsigned char>(decoded[0])] = id;
    }
  }

  for (int b = 0; b < 256; ++b) {
    if (t->byte_token_[b] == kInvalidToken)
      return fail("tekken.json lacks single-byte token " + std::to_string(b));
  }

  t->eos_ = t->FindSpecial("</s>").value_or(2U);
  t->pad_ = t->FindSpecial("<pad>").value_or(11U);
  return t;
}

std::optional<TokenId> Tokenizer::FindSpecial(std::string_view text) const {
  for (const auto& [s, id] : specials_) {
    if (s == text)
      return id;
  }
  return std::nullopt;
}

std::optional<TokenId> Tokenizer::FindToken(std::string_view bytes) const {
  const auto it = token_to_id_.find(std::string(bytes));
  if (it != token_to_id_.end())
    return it->second;
  return FindSpecial(bytes);
}

void Tokenizer::BpePiece(std::string_view piece,
                         std::vector<TokenId>* out) const {
  if (piece.empty())
    return;
  if (piece.size() == 1) {
    out->push_back(byte_token_[static_cast<unsigned char>(piece[0])]);
    return;
  }
  {
    thread_local std::string key;
    key.assign(piece);
    const auto it = token_to_id_.find(key);
    if (it != token_to_id_.end()) {
      out->push_back(it->second);
      return;
    }
  }

  struct Part {
    std::int32_t prev;
    std::int32_t next;
    std::uint32_t begin;
    std::uint32_t end;
  };
  struct Cand {
    TokenId id;
    std::int32_t left;
    std::uint32_t begin;
    std::uint32_t end;
    bool operator>(const Cand& o) const noexcept {
      return id != o.id ? id > o.id : left > o.left;
    }
  };

  const auto n = static_cast<std::int32_t>(piece.size());
  thread_local std::vector<Part> parts;
  parts.resize(static_cast<std::size_t>(n));
  for (std::int32_t i = 0; i < n; ++i) {
    parts[static_cast<std::size_t>(i)] = {
        i - 1, i + 1 < n ? i + 1 : -1, static_cast<std::uint32_t>(i),
        static_cast<std::uint32_t>(i + 1)};
  }

  std::priority_queue<Cand, std::vector<Cand>, std::greater<>> heap;
  thread_local std::string probe;
  const auto push = [&](std::int32_t left) {
    if (left < 0)
      return;
    const auto& lp = parts[static_cast<std::size_t>(left)];
    if (lp.next < 0)
      return;
    const std::uint32_t a = lp.begin;
    const std::uint32_t z =
        parts[static_cast<std::size_t>(lp.next)].end;
    probe.assign(piece.substr(a, z - a));
    if (const auto it = token_to_id_.find(probe); it != token_to_id_.end()) {
      heap.push({it->second, left, a, z});
    }
  };

  for (std::int32_t i = 0; i + 1 < n; ++i)
    push(i);

  while (!heap.empty()) {
    const Cand c = heap.top();
    heap.pop();
    auto& l = parts[static_cast<std::size_t>(c.left)];
    if (l.end <= l.begin || l.next < 0 ||
        parts[static_cast<std::size_t>(l.next)].end != c.end) {
      continue;
    }
    auto& r = parts[static_cast<std::size_t>(l.next)];
    l.end = r.end;
    r.end = r.begin;
    l.next = r.next;
    if (l.next >= 0)
      parts[static_cast<std::size_t>(l.next)].prev = c.left;
    push(l.prev);
    push(c.left);
  }

  for (std::int32_t i = 0; i >= 0;
       i = parts[static_cast<std::size_t>(i)].next) {
    const auto& p = parts[static_cast<std::size_t>(i)];
    const std::string_view sub = piece.substr(p.begin, p.end - p.begin);
    if (sub.size() == 1) {
      out->push_back(byte_token_[static_cast<unsigned char>(sub[0])]);
    } else {
      probe.assign(sub);
      out->push_back(token_to_id_.at(probe));
    }
  }
}

void Tokenizer::EncodeOrdinary(std::string_view text,
                               std::vector<TokenId>* out) const {
  thread_local std::vector<std::pair<std::uint32_t, std::uint32_t>> pieces;
  pieces.clear();
  SplitPieces(text, &pieces);
  for (const auto& [b, e] : pieces)
    BpePiece(text.substr(b, e - b), out);
}

void Tokenizer::Encode(std::string_view text, bool parse_special,
                       std::vector<TokenId>* out) const {
  if (!parse_special || specials_.empty()) {
    EncodeOrdinary(text, out);
    return;
  }
  std::size_t seg = 0;
  std::size_t i = 0;
  while (i < text.size()) {
    if (!special_first_byte_[static_cast<unsigned char>(text[i])]) {
      ++i;
      continue;
    }
    const std::pair<std::string, TokenId>* hit = nullptr;
    for (const auto& s : specials_) {
      if (text.compare(i, s.first.size(), s.first) == 0) {
        hit = &s;
        break;
      }
    }
    if (hit == nullptr) {
      ++i;
      continue;
    }
    if (i > seg)
      EncodeOrdinary(text.substr(seg, i - seg), out);
    out->push_back(hit->second);
    i += hit->first.size();
    seg = i;
  }
  if (seg < text.size())
    EncodeOrdinary(text.substr(seg), out);
}

std::vector<TokenId> Tokenizer::Encode(std::string_view text,
                                       bool parse_special) const {
  std::vector<TokenId> out;
  out.reserve(text.size() / 3 + 4);
  Encode(text, parse_special, &out);
  return out;
}

std::string_view Tokenizer::TokenBytes(TokenId id) const {
  return id < bytes_.size() ? std::string_view(bytes_[id]) : std::string_view();
}

void Tokenizer::DecodeTo(std::span<const TokenId> ids, std::string* out) const {
  for (const auto id : ids)
    out->append(TokenBytes(id));
}

std::string Tokenizer::Decode(std::span<const TokenId> ids) const {
  std::string out;
  DecodeTo(ids, &out);
  return out;
}

std::size_t IncompleteUtf8Tail(std::string_view s) {
  const std::size_t n = s.size();
  for (std::size_t back = 1; back <= 3 && back <= n; ++back) {
    const auto c = static_cast<unsigned char>(s[n - back]);
    if ((c & 0xC0) == 0x80)
      continue;
    std::size_t need = 0;
    if (c >= 0xC2 && c <= 0xDF)
      need = 2;
    else if (c >= 0xE0 && c <= 0xEF)
      need = 3;
    else if (c >= 0xF0 && c <= 0xF4)
      need = 4;
    return (need > back) ? back : 0;
  }
  return 0;
}

std::string StreamDecoder::Push(TokenId id) {
  pending_.append(tok_->TokenBytes(id));
  const std::size_t hold = IncompleteUtf8Tail(pending_);
  std::string out = pending_.substr(0, pending_.size() - hold);
  pending_.erase(0, pending_.size() - hold);
  return out;
}

std::string StreamDecoder::Flush() {
  std::string out;
  out.swap(pending_);
  return out;
}

}  // namespace gufo::ext::nemochonk_exl3::text
