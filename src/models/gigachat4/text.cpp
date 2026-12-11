#include "text.hpp"

#include <unicode/unistr.h>

#include <algorithm>
#include <gufo/ext/json.hpp>
#include <stdexcept>
#include <unordered_set>

#include "giga_tools.hpp"

namespace gufo::models::gigachat4 {
Text::Text(const core::GgufReader& reader) {
  if (reader.GetMetadataString("tokenizer.ggml.pre").value_or("") !=
      "gigachat4")
    throw std::invalid_argument("GigaChat4 tokenizer metadata required");
  auto tv = reader.GetMetadataStringArray("tokenizer.ggml.tokens");
  auto mv = reader.GetMetadataStringArray("tokenizer.ggml.merges");
  std::vector<std::string> tokens(tv.begin(), tv.end()),
      merges(mv.begin(), mv.end());
  const auto* types = reader.FindMetadata("tokenizer.ggml.token_type");
  const auto* values =
      types ? std::get_if<std::vector<std::int64_t>>(&types->value) : nullptr;
  const auto* uvalues =
      types ? std::get_if<std::vector<std::uint64_t>>(&types->value) : nullptr;
  std::unordered_map<std::string, std::uint32_t> special;
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    auto kind = values && i < values->size()     ? (*values)[i]
                : uvalues && i < uvalues->size() ? (*uvalues)[i]
                                                 : 0;
    if (kind == 3 || kind == 4 || tokens[i] == "<s>" || tokens[i] == "</s>") {
      special[tokens[i]] = i;
      special_.emplace_back(tokens[i], i);
    }
  }
  if (!special.contains("<|message_sep|>\n\n"))
    throw std::invalid_argument("missing GigaChat4 message separator");
  message_end_ = special.at("<|message_sep|>\n\n");
  std::string error;
  bpe_ = tokenization::QwenTokenizer::CreateFromVocabulary(tokens, merges,
                                                           special, &error);
  if (!bpe_)
    throw std::runtime_error(error);
  // Exact GigaChat4 split; unlike the Qwen split it keeps case-dependent words.
  constexpr auto pattern =
      R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
  UErrorCode status = U_ZERO_ERROR;
  split_.reset(icu::RegexPattern::compile(icu::UnicodeString::fromUTF8(pattern),
                                          0, status));
  if (U_FAILURE(status))
    throw std::runtime_error("GigaChat4 split regex failed");
}
std::vector<std::uint32_t> Text::Encode(std::string_view input,
                                        bool special) const {
  std::vector<std::uint32_t> result;
  auto ordinary = [&](std::string_view part) {
    auto text = icu::UnicodeString::fromUTF8(
        icu::StringPiece(part.data(), int(part.size())));
    UErrorCode status = U_ZERO_ERROR;
    std::unique_ptr<icu::RegexMatcher> matcher(split_->matcher(text, status));
    int end = 0;
    while (matcher->find(status)) {
      if (matcher->start(status) != end)
        throw std::runtime_error("unmatched tokenizer input");
      std::string piece;
      matcher->group(status).toUTF8String(piece);
      auto ids = bpe_->Encode(piece, {.parse_special_tokens = false});
      result.insert(result.end(), ids.begin(), ids.end());
      end = matcher->end(status);
    }
    if (U_FAILURE(status) || end != text.length())
      throw std::runtime_error("tokenizer split failed");
  };
  std::size_t pos = 0;
  while (pos < input.size()) {
    std::size_t next = input.size();
    const std::pair<std::string, std::uint32_t>* found = nullptr;
    if (special)
      for (auto& t : special_) {
        auto at = input.find(t.first, pos);
        if (at < next ||
            (at == next && found && t.first.size() > found->first.size())) {
          next = at;
          found = &t;
        }
      }
    ordinary(input.substr(pos, next - pos));
    if (!found)
      break;
    result.push_back(found->second);
    pos = next + found->first.size();
  }
  return result;
}
std::string Text::Decode(std::span<const std::uint32_t> tokens) const {
  return bpe_->Decode(tokens);
}
std::string Text::Piece(std::uint32_t token) const {
  return bpe_->DecodeTokenCopy(token);
}
bool Text::IsStop(std::uint32_t token) const {
  return token == 2 || token == message_end_;
}
namespace {
using Segment = std::pair<std::string, bool>;
std::vector<Segment> RenderSegments(const ext::ChatRequest& r) {
  std::vector<Segment> out;
  auto append = [&](std::string_view s, bool control = false) {
    if (!out.empty() && out.back().second == control)
      out.back().first += s;
    else
      out.emplace_back(s, control);
  };
  auto start = [&](std::string_view role) {
    append(role);
    append("<|role_sep|>\n", true);
  };
  auto end = [&]() { append("<|message_sep|>\n\n", true); };
  append("<s>", true);
  if (r.messages.empty() || r.messages.front().role != ext::ChatRole::kSystem) {
    start("system");
    append(
        "Ты — GigaChat 4. Соответствуешь законодательству Российской "
        "Федерации. Ограничение знаний: ноябрь, 2026 год.");
    end();
  }
  std::size_t last_user = 0;
  for (std::size_t i = 0; i < r.messages.size(); ++i)
    if (r.messages[i].role == ext::ChatRole::kUser)
      last_user = i;
  auto descriptions = [&]() {
    if (!r.tools.empty() &&
        r.tool_choice != ext::ChatRequest::ToolChoice::kNone) {
      start("function descriptions");
      append(GigaToolDescriptions(r.tools));
      end();
    }
  };
  if (r.messages.empty() || r.messages.front().role != ext::ChatRole::kSystem)
    descriptions();
  for (std::size_t i = 0; i < r.messages.size(); ++i) {
    const auto& m = r.messages[i];
    if (!m.images.empty())
      throw std::invalid_argument("GigaChat4 does not support images");
    if (m.role == ext::ChatRole::kTool) {
      if (!i || r.messages[i - 1].role != ext::ChatRole::kAssistant ||
          r.messages[i - 1].tool_calls.empty())
        throw std::invalid_argument(
            "GigaChat4 tool reply without preceding calls");
      const auto& calls = r.messages[i - 1].tool_calls;
      std::size_t finish = i;
      while (finish < r.messages.size() &&
             r.messages[finish].role == ext::ChatRole::kTool)
        ++finish;
      if (finish - i != calls.size())
        throw std::invalid_argument("GigaChat4 tool reply count mismatch");
      std::unordered_set<std::string> seen;
      start("function result");
      for (std::size_t n = 0; n < calls.size(); ++n) {
        const auto& call = calls[n];
        const ext::ChatMessage* reply = nullptr;
        if (call.id.empty()) {
          reply = &r.messages[i + n];
          if (!reply->tool_call_id.empty())
            throw std::invalid_argument("GigaChat4 partial tool call IDs");
        } else {
          if (!seen.insert(call.id).second)
            throw std::invalid_argument("GigaChat4 duplicate tool call ID");
          for (std::size_t j = i; j < finish; ++j)
            if (r.messages[j].tool_call_id == call.id) {
              if (reply)
                throw std::invalid_argument(
                    "GigaChat4 duplicate tool reply ID");
              reply = &r.messages[j];
            }
          if (!reply)
            throw std::invalid_argument("GigaChat4 missing tool reply ID");
        }
        if (n)
          append("\n");
        append("<function_response name=\"", true);
        append(call.name);
        append("\">", true);
        append(reply->content);
        append("</function_response>", true);
      }
      end();
      i = finish - 1;
      continue;
    }
    auto role = m.role == ext::ChatRole::kUser        ? "user"
                : m.role == ext::ChatRole::kAssistant ? "assistant"
                : m.role == ext::ChatRole::kDeveloper ? "developer"
                                                      : "system";
    start(role);
    if (m.role == ext::ChatRole::kAssistant) {
      append("<think>", true);
      if (r.reasoning.enabled.value_or(true) &&
          (r.reasoning.preserve_thinking.value_or(true) || i >= last_user))
        append(m.thought);
      append("</think>", true);
      if (!m.content.empty())
        append("\n\n");
    }
    append(m.content);
    append(m.framing_suffix);
    if (!m.tool_calls.empty()) {
      if (m.role != ext::ChatRole::kAssistant)
        throw std::invalid_argument("GigaChat4 calls require assistant role");
      std::unordered_set<std::string> ids;
      append("\n\n<｜GCML｜tool_calls>\n", true);
      for (std::size_t n = 0; n < m.tool_calls.size(); ++n) {
        const auto& call = m.tool_calls[n];
        if (call.id.empty() != m.tool_calls.front().id.empty() ||
            (!call.id.empty() && !ids.insert(call.id).second))
          throw std::invalid_argument(
              "GigaChat4 partial or duplicate tool call IDs");
        if (call.name.find_first_of("\"<>\r\n") != std::string::npos)
          throw std::invalid_argument("invalid GigaChat4 tool call name");
        if (n)
          append("\n");
        append("<｜GCML｜invoke name=\"", true);
        append(call.name);
        append("\">\n", true);
        if (call.partial_arguments)
          throw std::invalid_argument(
              "GigaChat4 incomplete historical tool arguments");
        for (const auto& a : call.arguments) {
          if (a.name.find_first_of("\"<>\r\n") != std::string::npos)
            throw std::invalid_argument("invalid GigaChat4 parameter name");
          append("<｜GCML｜parameter name=\"", true);
          append(a.name);
          append(a.is_string ? "\" string=\"true\">" : "\" string=\"false\">",
                 true);
          append(a.is_string ? a.value : json::parse(a.value).tojson());
          append("</｜GCML｜parameter>\n", true);
        }
        append("</｜GCML｜invoke>", true);
      }
      append("\n</｜GCML｜tool_calls>", true);
      if (i + 1 >= r.messages.size() ||
          r.messages[i + 1].role != ext::ChatRole::kTool)
        throw std::invalid_argument("GigaChat4 tool calls require replies");
    }
    end();
    if (!i && m.role == ext::ChatRole::kSystem)
      descriptions();
  }
  start("assistant");
  append("<think>", true);
  if (!r.reasoning.enabled.value_or(true)) {
    append("</think>", true);
    append("\n\n");
  }
  return out;
}
}  // namespace
std::string Text::Render(const ext::ChatRequest& r) const {
  std::string out;
  for (const auto& [text, control] : RenderSegments(r))
    out += text;
  return out;
}
std::vector<std::uint32_t> Text::EncodeChat(const ext::ChatRequest& r) const {
  std::vector<std::uint32_t> out;
  std::string ordinary;
  auto flush = [&]() {
    auto ids = Encode(ordinary, false);
    out.insert(out.end(), ids.begin(), ids.end());
    ordinary.clear();
  };
  for (const auto& [text, control] : RenderSegments(r)) {
    if (!control) {
      ordinary += text;
      continue;
    }
    std::size_t pos = 0;
    while (pos < text.size()) {
      std::size_t next = text.size();
      const std::pair<std::string, std::uint32_t>* found = nullptr;
      for (const auto& t : special_) {
        auto at = text.find(t.first, pos);
        if (at < next ||
            (at == next && found && t.first.size() > found->first.size())) {
          next = at;
          found = &t;
        }
      }
      ordinary += text.substr(pos, next - pos);
      if (!found)
        break;
      flush();
      out.push_back(found->second);
      pos = next + found->first.size();
    }
  }
  flush();
  return out;
}
}  // namespace gufo::models::gigachat4
