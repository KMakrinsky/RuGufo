#pragma once
#include <unicode/regex.h>

#include <gufo/ext/families/qwen/text/tokenizer.hpp>
#include <gufo/ext/text.hpp>

namespace gufo::models::gigachat4 {
class Text {
public:
  explicit Text(const core::GgufReader& reader);
  std::vector<std::uint32_t> Encode(std::string_view text, bool special) const;
  std::string Decode(std::span<const std::uint32_t> tokens) const;
  std::string Piece(std::uint32_t token) const;
  std::string Render(const ext::ChatRequest& request) const;
  std::vector<std::uint32_t> EncodeChat(const ext::ChatRequest& request) const;
  bool IsStop(std::uint32_t token) const;

private:
  std::unique_ptr<tokenization::QwenTokenizer> bpe_;
  std::unique_ptr<icu::RegexPattern> split_;
  std::vector<std::pair<std::string, std::uint32_t>> special_;
  std::uint32_t message_end_{};
};
}  // namespace gufo::models::gigachat4
