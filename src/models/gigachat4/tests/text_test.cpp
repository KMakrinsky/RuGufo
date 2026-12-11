#include "src/models/gigachat4/text.hpp"

#include <fstream>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <iterator>

#include "src/models/gigachat4/giga_tools.hpp"
#include "src/models/gigachat4/provider.hpp"

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--tool-parser") {
    try {
      using namespace gufo::models::gigachat4;
      auto dialect = GigaToolDialect();
      const std::string wire =
          "<｜GCML｜tool_calls>\n<｜GCML｜invoke name=\"read_file\">\n"
          "<｜GCML｜parameter name=\"path\" "
          "string=\"true\">C:\\данные\\a.txt</｜GCML｜parameter>\n"
          "<｜GCML｜parameter name=\"limit\" "
          "string=\"false\">7</｜GCML｜parameter>\n"
          "</｜GCML｜invoke>\n</｜GCML｜tool_calls>";
      std::vector<ScannedToolCall> calls;
      std::vector<std::pair<std::size_t, std::size_t>> spans;
      ScanGigaToolCalls(wire, dialect.markers, &calls, &spans, false);
      if (calls.size() != 1 || !calls[0].valid || !calls[0].complete ||
          calls[0].name != "read_file" || calls[0].arguments.size() != 2 ||
          calls[0].arguments[0].value != "C:\\данные\\a.txt" ||
          calls[0].arguments[1].is_string ||
          calls[0].arguments[1].value != "7" || spans.size() != 1 ||
          spans[0].first != 0 || spans[0].second != wire.size())
        return 1;
      for (std::size_t size = 0; size < wire.size(); ++size) {
        calls.clear();
        spans.clear();
        ScanGigaToolCalls(std::string_view(wire).substr(0, size),
                          dialect.markers, &calls, &spans, true);
        if (calls.size() > 1)
          return 2;
        if (!calls.empty() && calls[0].unfinished &&
            !std::string_view("C:\\данные\\a.txt")
                 .starts_with(calls[0].unfinished->value))
          return 3;
      }
      auto malformed = wire;
      malformed.replace(malformed.find(">7<") + 1, 1, "not-json");
      calls.clear();
      spans.clear();
      ScanGigaToolCalls(malformed, dialect.markers, &calls, &spans, false);
      if (!calls.empty())
        return 4;
      auto schema = gufo::json::parse(
          R"({"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"}},"required":["path","limit"],"additionalProperties":false})");
      using Grammar = gufo::sampling::JsonConstraint;
      auto parameters = Grammar::ToolParameters(schema, true, *dialect.syntax);
      auto grammar = Grammar::WithTools(nullptr, {{"read_file", parameters}},
                                        true, false, *dialect.syntax);
      auto state = grammar->Start();
      for (unsigned char c : wire) {
        state = grammar->Advance(state, c);
        if (state.empty())
          return 5;
      }
      if (!grammar->Complete(state))
        return 6;
      std::cout
          << "PASS GCML parser, all streaming boundaries and native grammar\n";
      return 0;
    } catch (const std::exception& e) {
      std::cerr << e.what() << '\n';
      return 10;
    }
  }
  if (argc != 4)
    return 77;
  try {
    std::string error;
    auto reader = gufo::core::GgufReader::OpenFile(argv[1], &error);
    if (!reader)
      throw std::runtime_error(error);
    gufo::models::gigachat4::Validate(*reader, true);
    gufo::models::gigachat4::Text text(*reader);
    std::ifstream input(argv[3], std::ios::binary);
    if (!input)
      throw std::runtime_error("cannot open text fixture");
    std::string source((std::istreambuf_iterator<char>(input)), {});
    std::vector<std::uint32_t> tokens;
    const std::string mode(argv[2]);
    if (mode == "raw" || mode == "special")
      tokens = text.Encode(source, mode == "special");
    else {
      gufo::ext::ChatRequest request;
      request.reasoning.enabled = mode != "instant";
      if (mode == "history") {
        request.messages.emplace_back(gufo::ext::ChatRole::kSystem, "");
        request.messages.emplace_back(gufo::ext::ChatRole::kUser,
                                      "Первый вопрос");
        request.messages.emplace_back(gufo::ext::ChatRole::kAssistant,
                                      "Первый ответ", "", "Проверка");
      }
      if (mode == "request") {
        using gufo::ext::ChatRole;
        auto input = gufo::json::parse(source);
        if (auto v = input.find("reasoning"))
          request.reasoning.enabled = v->as_bool();
        if (auto v = input.find("preserve_thinking"))
          request.reasoning.preserve_thinking = v->as_bool();
        for (auto t : input["tools"].items()) {
          auto f = t["function"];
          request.tools.push_back({f.member_str("name"),
                                   f.member_str("description"),
                                   f["parameters"].dump(), t.dump()});
        }
        for (auto m : input["messages"].items()) {
          const auto role = m.member_str("role");
          gufo::ext::ChatMessage message(
              role == "system"      ? ChatRole::kSystem
              : role == "assistant" ? ChatRole::kAssistant
              : role == "tool"      ? ChatRole::kTool
              : role == "developer" ? ChatRole::kDeveloper
                                    : ChatRole::kUser,
              m.member_str("content"), m.member_str("name"),
              m.member_str("reasoning_content"));
          message.tool_call_id = m.member_str("tool_call_id");
          for (auto c : m["tool_calls"].items()) {
            gufo::ext::ChatMessage::ToolCall call;
            call.id = c.member_str("id");
            call.name = c["function"].member_str("name");
            for (const auto& [key, val] : c["function"]["arguments"].members())
              call.arguments.push_back(
                  {key, val.is_string() ? val.str() : val.dump(),
                   val.is_string()});
            message.tool_calls.push_back(std::move(call));
          }
          request.messages.push_back(std::move(message));
        }
      } else
        request.messages.emplace_back(gufo::ext::ChatRole::kUser, source);
      tokens = text.EncodeChat(request);
      std::ofstream rendered(std::string(argv[3]) + ".rendered",
                             std::ios::binary);
      rendered << text.Render(request);
    }
    std::cout << '[';
    for (std::size_t i = 0; i < tokens.size(); ++i)
      std::cout << (i ? "," : "") << tokens[i];
    std::cout << "]\n";
    if (text.Decode(tokens).empty() && !source.empty())
      throw std::runtime_error("empty decoded text");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
