#pragma once
#include <array>
#include <gufo/ext/text.hpp>
namespace gufo::models::gigachat4 {
struct GigaToolSyntax {
  static constexpr std::string_view kCallsOpen = "<｜GCML｜tool_calls>";
  static constexpr std::array<std::string_view, 1> kInvokeOpens{
      "<｜GCML｜invoke"};
  static constexpr std::array<std::string_view, 1> kInvokeCloses{
      "</｜GCML｜invoke>"};
  static constexpr std::array<std::string_view, 1> kParameterOpens{
      "<｜GCML｜parameter"};
  static constexpr std::array<std::string_view, 1> kParameterCloses{
      "</｜GCML｜parameter>"};
};
using ScannedToolCall = ext::ScannedToolCall;
using ScannedToolArgument = ext::ScannedToolArgument;
void ScanGigaToolCalls(std::string_view, std::span<const std::string_view>,
                       std::vector<ScannedToolCall>*,
                       std::vector<std::pair<std::size_t, std::size_t>>*, bool);
ext::ToolDialect GigaToolDialect();
std::string GigaToolDescriptions(std::span<const ext::ChatTool> tools);
}  // namespace gufo::models::gigachat4
