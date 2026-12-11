#include "provider.hpp"

#include <gufo/ext/generated/gigachat4_constants.hpp>
#include <gufo/ext/registry.hpp>
namespace gufo::models::gigachat4 {
bool Probe(const core::GgufReader& r) {
  return r.GetMetadataString("general.architecture").value_or("") ==
             "gigachat4" &&
         r.GetMetadataUint32("gigachat4.embedding_length").value_or(0) ==
             2560 &&
         r.HasTensor("blk.31.attn_q_a.weight") &&
         r.HasTensor("token_embd.weight");
}
bool ProbePath(std::string_view path) {
  std::string error;
  auto r = core::GgufReader::OpenFile(std::string(path), &error);
  return r && Probe(*r);
}
}  // namespace gufo::models::gigachat4
void gigachat4_provider_register(gufo::ext::Registry& r) {
  r.AddProvider(gufo::ext::generated::extension_gigachat4::kProvider_gigachat4);
  r.AddTextProvider(
      {.id = "gigachat4",
       .probe = &gufo::models::gigachat4::ProbePath,
       .probe_gguf = &gufo::models::gigachat4::Probe,
       .create = &gufo::models::gigachat4::Create,
       .bench_driver = &gufo::models::gigachat4::RunBenchmark,
       .speculative_defaults = {
           {.backend = "mtp", .max_draft_tokens = 3, .min_draft_tokens = 1}}});
}
