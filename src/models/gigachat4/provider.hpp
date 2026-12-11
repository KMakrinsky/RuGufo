#pragma once
#include <gufo/ext/text.hpp>
namespace gufo::models::gigachat4 {
bool Probe(const core::GgufReader&);
bool ProbePath(std::string_view);
void Validate(const core::GgufReader&, bool mtp);
std::shared_ptr<ext::TextModelRunner> Create(const ext::TextRunnerOptions&,
                                             std::string*);
int RunBenchmark(const ext::TextBenchOptions&,
                 const std::shared_ptr<const core::GgufReader>&,
                 std::chrono::steady_clock::time_point);
}  // namespace gufo::models::gigachat4
