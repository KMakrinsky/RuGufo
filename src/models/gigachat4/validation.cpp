#include <array>
#include <cmath>
#include <stdexcept>

#include "provider.hpp"
namespace gufo::models::gigachat4 {
void Validate(const core::GgufReader& reader, bool mtp) {
  auto fail = [](const std::string& field) {
    throw std::invalid_argument("unsupported GigaChat4 preview layout: " +
                                field);
  };
  if (reader.GetMetadataUint32("gigachat4.norm_gate_rank") !=
      std::optional<std::uint32_t>{16})
    fail("gigachat4.norm_gate_rank");
  if (reader.GetMetadataUint32("gigachat4.block_count") !=
      std::optional<std::uint32_t>{33})
    fail("gigachat4.block_count");
  if (reader.GetMetadataUint32("gigachat4.context_length") !=
      std::optional<std::uint32_t>{1048576})
    fail("gigachat4.context_length");
  if (reader.GetMetadataUint32("gigachat4.embedding_length") !=
      std::optional<std::uint32_t>{2560})
    fail("gigachat4.embedding_length");
  if (reader.GetMetadataUint32("gigachat4.feed_forward_length") !=
      std::optional<std::uint32_t>{8192})
    fail("gigachat4.feed_forward_length");
  if (reader.GetMetadataUint32("gigachat4.attention.head_count") !=
      std::optional<std::uint32_t>{32})
    fail("gigachat4.attention.head_count");
  if (reader.GetMetadataUint32("gigachat4.attention.head_count_kv") !=
      std::optional<std::uint32_t>{1})
    fail("gigachat4.attention.head_count_kv");
  if (reader.GetMetadataString("gigachat4.rope.scaling.type").value_or("") !=
      "yarn")
    fail("gigachat4.rope.scaling.type");
  if (!reader.GetMetadataFloat32("gigachat4.rope.scaling.factor") ||
      std::abs(*reader.GetMetadataFloat32("gigachat4.rope.scaling.factor") -
               32.0f) > std::abs(32.0f) * 1e-6f)
    fail("gigachat4.rope.scaling.factor");
  if (reader.GetMetadataUint32(
          "gigachat4.rope.scaling.original_context_length") !=
      std::optional<std::uint32_t>{32768})
    fail("gigachat4.rope.scaling.original_context_length");
  if (!reader.GetMetadataFloat32("gigachat4.rope.scaling.yarn_beta_fast") ||
      std::abs(
          *reader.GetMetadataFloat32("gigachat4.rope.scaling.yarn_beta_fast") -
          32.0f) > std::abs(32.0f) * 1e-6f)
    fail("gigachat4.rope.scaling.yarn_beta_fast");
  if (!reader.GetMetadataFloat32("gigachat4.rope.scaling.yarn_beta_slow") ||
      std::abs(
          *reader.GetMetadataFloat32("gigachat4.rope.scaling.yarn_beta_slow") -
          1.0f) > std::abs(1.0f) * 1e-6f)
    fail("gigachat4.rope.scaling.yarn_beta_slow");
  if (!reader.GetMetadataFloat32("gigachat4.rope.freq_base") ||
      std::abs(*reader.GetMetadataFloat32("gigachat4.rope.freq_base") -
               100000.0f) > std::abs(100000.0f) * 1e-6f)
    fail("gigachat4.rope.freq_base");
  if (!reader.GetMetadataFloat32(
          "gigachat4.attention.layer_norm_rms_epsilon") ||
      std::abs(*reader.GetMetadataFloat32(
                   "gigachat4.attention.layer_norm_rms_epsilon") -
               9.999999974752427e-07f) >
          std::abs(9.999999974752427e-07f) * 1e-6f)
    fail("gigachat4.attention.layer_norm_rms_epsilon");
  if (reader.GetMetadataUint32("gigachat4.expert_count") !=
      std::optional<std::uint32_t>{192})
    fail("gigachat4.expert_count");
  if (reader.GetMetadataUint32("gigachat4.expert_used_count") !=
      std::optional<std::uint32_t>{8})
    fail("gigachat4.expert_used_count");
  if (reader.GetMetadataUint32("gigachat4.expert_group_count") !=
      std::optional<std::uint32_t>{1})
    fail("gigachat4.expert_group_count");
  if (reader.GetMetadataUint32("gigachat4.expert_group_used_count") !=
      std::optional<std::uint32_t>{1})
    fail("gigachat4.expert_group_used_count");
  if (reader.GetMetadataUint32("gigachat4.expert_gating_func") !=
      std::optional<std::uint32_t>{2})
    fail("gigachat4.expert_gating_func");
  if (reader.GetMetadataUint32("gigachat4.leading_dense_block_count") !=
      std::optional<std::uint32_t>{1})
    fail("gigachat4.leading_dense_block_count");
  if (reader.GetMetadataUint32("gigachat4.vocab_size") !=
      std::optional<std::uint32_t>{128256})
    fail("gigachat4.vocab_size");
  if (reader.GetMetadataUint32("gigachat4.attention.q_lora_rank") !=
      std::optional<std::uint32_t>{1536})
    fail("gigachat4.attention.q_lora_rank");
  if (reader.GetMetadataUint32("gigachat4.attention.kv_lora_rank") !=
      std::optional<std::uint32_t>{512})
    fail("gigachat4.attention.kv_lora_rank");
  if (reader.GetMetadataUint32("gigachat4.attention.key_length") !=
      std::optional<std::uint32_t>{576})
    fail("gigachat4.attention.key_length");
  if (reader.GetMetadataUint32("gigachat4.attention.value_length") !=
      std::optional<std::uint32_t>{512})
    fail("gigachat4.attention.value_length");
  if (reader.GetMetadataUint32("gigachat4.attention.key_length_mla") !=
      std::optional<std::uint32_t>{192})
    fail("gigachat4.attention.key_length_mla");
  if (reader.GetMetadataUint32("gigachat4.attention.value_length_mla") !=
      std::optional<std::uint32_t>{128})
    fail("gigachat4.attention.value_length_mla");
  if (reader.GetMetadataUint32("gigachat4.expert_feed_forward_length") !=
      std::optional<std::uint32_t>{768})
    fail("gigachat4.expert_feed_forward_length");
  if (reader.GetMetadataUint32("gigachat4.expert_shared_count") !=
      std::optional<std::uint32_t>{1})
    fail("gigachat4.expert_shared_count");
  if (!reader.GetMetadataFloat32("gigachat4.expert_weights_scale") ||
      std::abs(*reader.GetMetadataFloat32("gigachat4.expert_weights_scale") -
               2.5f) > std::abs(2.5f) * 1e-6f)
    fail("gigachat4.expert_weights_scale");
  if (reader.GetMetadataBool("gigachat4.expert_weights_norm") !=
      std::optional<bool>{true})
    fail("gigachat4.expert_weights_norm");
  if (reader.GetMetadataUint32("gigachat4.rope.dimension_count") !=
      std::optional<std::uint32_t>{64})
    fail("gigachat4.rope.dimension_count");
  if (!reader.GetMetadataFloat32(
          "gigachat4.rope.scaling.yarn_log_multiplier") ||
      std::abs(*reader.GetMetadataFloat32(
                   "gigachat4.rope.scaling.yarn_log_multiplier") -
               0.10000000149011612f) > std::abs(0.10000000149011612f) * 1e-6f)
    fail("gigachat4.rope.scaling.yarn_log_multiplier");
  if (reader.GetMetadataUint32("gigachat4.nextn_predict_layers") !=
      std::optional<std::uint32_t>{1})
    fail("gigachat4.nextn_predict_layers");
  if (reader.GetMetadataUint32("gigachat4.attention.indexer.head_count") !=
      std::optional<std::uint32_t>{64})
    fail("gigachat4.attention.indexer.head_count");
  if (reader.GetMetadataUint32("gigachat4.attention.indexer.key_length") !=
      std::optional<std::uint32_t>{128})
    fail("gigachat4.attention.indexer.key_length");
  if (reader.GetMetadataUint32("gigachat4.attention.indexer.top_k") !=
      std::optional<std::uint32_t>{2048})
    fail("gigachat4.attention.indexer.top_k");
  if (reader.GetMetadataUint32("gigachat4.expert_shared_feed_forward_length") !=
      std::optional<std::uint32_t>{768})
    fail("gigachat4.expert_shared_feed_forward_length");
  if (reader.GetMetadataUint32("gigachat4.ssm.conv_kernel") !=
      std::optional<std::uint32_t>{4})
    fail("gigachat4.ssm.conv_kernel");
  if (reader.GetMetadataUint32("gigachat4.ssm.state_size") !=
      std::optional<std::uint32_t>{128})
    fail("gigachat4.ssm.state_size");
  if (reader.GetMetadataUint32("gigachat4.ssm.group_count") !=
      std::optional<std::uint32_t>{16})
    fail("gigachat4.ssm.group_count");
  if (reader.GetMetadataUint32("gigachat4.ssm.time_step_rank") !=
      std::optional<std::uint32_t>{32})
    fail("gigachat4.ssm.time_step_rank");
  if (reader.GetMetadataUint32("gigachat4.ssm.inner_size") !=
      std::optional<std::uint32_t>{4096})
    fail("gigachat4.ssm.inner_size");
  if (!reader.GetMetadataFloat32("gigachat4.final_logit_softcapping") ||
      std::abs(*reader.GetMetadataFloat32("gigachat4.final_logit_softcapping") -
               30.0f) > std::abs(30.0f) * 1e-6f)
    fail("gigachat4.final_logit_softcapping");
  struct Expected {
    const char* name;
    std::uint64_t bytes;
    int type;
    std::array<std::uint64_t, 4> dims;
  };
  static constexpr Expected expected[] = {
      {"output.weight", 269337600, 14, {2560, 128256, 1, 1}},
      {"output_norm.weight", 10240, 0, {2560, 1, 1, 1}},
      {"output_norm_gate_down.weight", 163840, 0, {16, 2560, 1, 1}},
      {"output_norm_gate_up.weight", 163840, 0, {2560, 16, 1, 1}},
      {"token_embd.weight", 184688640, 12, {2560, 128256, 1, 1}},
      {"blk.0.attn_gate.weight", 5898240, 12, {2560, 4096, 1, 1}},
      {"blk.0.attn_norm.weight", 10240, 0, {2560, 1, 1, 1}},
      {"blk.0.attn_norm_gate_down.weight", 163840, 0, {16, 2560, 1, 1}},
      {"blk.0.attn_norm_gate_up.weight", 163840, 0, {2560, 16, 1, 1}},
      {"blk.0.attn_qkv.weight", 17203200, 14, {2560, 8192, 1, 1}},
      {"blk.0.ffn_down.weight", 17203200, 14, {8192, 2560, 1, 1}},
      {"blk.0.ffn_gate.weight", 11796480, 12, {2560, 8192, 1, 1}},
      {"blk.0.ffn_norm.weight", 10240, 0, {2560, 1, 1, 1}},
      {"blk.0.ffn_norm_gate_down.weight", 163840, 0, {16, 2560, 1, 1}},
      {"blk.0.ffn_norm_gate_up.weight", 163840, 0, {2560, 16, 1, 1}},
      {"blk.0.ffn_up.weight", 11796480, 12, {2560, 8192, 1, 1}},
      {"blk.0.post_attention_norm.weight", 10240, 0, {2560, 1, 1, 1}},
      {"blk.0.post_attention_norm_gate_down.weight",
       163840,
       0,
       {16, 2560, 1, 1}},
      {"blk.0.post_attention_norm_gate_up.weight", 163840, 0, {2560, 16, 1, 1}},
      {"blk.0.post_ffw_norm.weight", 10240, 0, {2560, 1, 1, 1}},
      {"blk.0.post_ffw_norm_gate_down.weight", 163840, 0, {16, 2560, 1, 1}},
      {"blk.0.post_ffw_norm_gate_up.weight", 163840, 0, {2560, 16, 1, 1}},
      {"blk.0.ssm_a", 128, 0, {32, 1, 1, 1}},
      {"blk.0.ssm_alpha.weight", 46080, 12, {2560, 32, 1, 1}},
      {"blk.0.ssm_beta.weight", 46080, 12, {2560, 32, 1, 1}},
      {"blk.0.ssm_conv1d.weight", 131072, 0, {4, 8192, 1, 1}},
      {"blk.0.ssm_dt.bias", 128, 0, {32, 1, 1, 1}},
      {"blk.0.ssm_norm.weight", 512, 0, {128, 1, 1, 1}},
      {"blk.0.ssm_out.weight", 5898240, 12, {4096, 2560, 1, 1}},
      {"blk.1.attn_gate.weight", 5898240, 12, {2560, 4096, 1, 1}},
      {"blk.1.attn_norm.weight", 10240, 0, {2560, 1, 1, 1}},
      {"blk.1.attn_norm_gate_down.weight", 163840, 0, {16, 2560, 1, 1}},
      {"blk.1.attn_norm_gate_up.weight", 163840, 0, {2560, 16, 1, 1}},
      {"blk.1.attn_qkv.weight", 17203200, 14, {2560, 8192, 1, 1}},
      {"blk.1.exp_probs_b.bias", 768, 0, {192, 1, 1, 1}},
      {"blk.1.ffn_down_exps.weight", 309657600, 14, {768, 2560, 192, 1}},
      {"blk.1.ffn_down_shexp.weight", 1612800, 14, {768, 2560, 1, 1}},
      {"blk.1.ffn_gate_exps.weight", 212336640, 12, {2560, 768, 192, 1}},
      {"blk.1.ffn_gate_inp.weight", 1966080, 0, {2560, 192, 1, 1}},
      {"blk.1.ffn_gate_shexp.weight", 1105920, 12, {2560, 768, 1, 1}},
      {"blk.1.ffn_norm.weight", 10240, 0, {2560, 1, 1, 1}},
      {"blk.1.ffn_norm_gate_down.weight", 163840, 0, {16, 2560, 1, 1}},
      {"blk.1.ffn_norm_gate_up.weight", 163840, 0, {2560, 16, 1, 1}},
      {"blk.1.ffn_up_exps.weight", 212336640, 12, {2560, 768, 192, 1}},
      {"blk.1.ffn_up_shexp.weight", 1105920, 12, {2560, 768, 1, 1}},
      {"blk.1.post_attention_norm.weight", 10240, 0, {2560, 1, 1, 1}},
      {"blk.1.post_attention_norm_gate_down.weight",
       163840,
       0,
       {16, 2560, 1, 1}},
      {"blk.1.post_attention_norm_gate_up.weight", 163840, 0, {2560, 16, 1, 1}},
      {"blk.1.post_ffw_norm.weight", 10240, 0, {2560, 1, 1, 1}},
      {"blk.1.post_ffw_norm_gate_down.weight", 163840, 0, {16, 2560, 1, 1}},
      {"blk.1.post_ffw_norm_gate_up.weight", 163840, 0, {2560, 16, 1, 1}},
      {"blk.1.ssm_a", 128, 0, {32, 1, 1, 1}},
      {"blk.1.ssm_alpha.weight", 46080, 12, {2560, 32, 1, 1}},
      {"blk.1.ssm_beta.weight", 46080, 12, {2560, 32, 1, 1}},
      {"blk.1.ssm_conv1d.weight", 131072, 0, {4, 8192, 1, 1}},
      {"blk.1.ssm_dt.bias", 128, 0, {32, 1, 1, 1}},
      {"blk.1.ssm_norm.weight", 512, 0, {128, 1, 1, 1}},
      {"blk.1.ssm_out.weight", 5898240, 12, {4096, 2560, 1, 1}},
      {"blk.3.attn_gate.weight", 5898240, 12, {2560, 4096, 1, 1}},
      {"blk.3.attn_k_b.weight", 1441792, 6, {128, 512, 32, 1}},
      {"blk.3.attn_kv_a_mqa.weight", 829440, 12, {2560, 576, 1, 1}},
      {"blk.3.attn_kv_a_norm.weight", 2048, 0, {512, 1, 1, 1}},
      {"blk.3.attn_kv_a_norm_gate_down.weight", 32768, 0, {16, 512, 1, 1}},
      {"blk.3.attn_kv_a_norm_gate_up.weight", 32768, 0, {512, 16, 1, 1}},
      {"blk.3.attn_norm.weight", 10240, 0, {2560, 1, 1, 1}},
      {"blk.3.attn_norm_gate_down.weight", 163840, 0, {16, 2560, 1, 1}},
      {"blk.3.attn_norm_gate_up.weight", 163840, 0, {2560, 16, 1, 1}},
      {"blk.3.attn_output.weight", 5898240, 12, {4096, 2560, 1, 1}},
      {"blk.3.attn_q_a.weight", 2211840, 12, {2560, 1536, 1, 1}},
      {"blk.3.attn_q_a_norm.weight", 6144, 0, {1536, 1, 1, 1}},
      {"blk.3.attn_q_a_norm_gate_down.weight", 98304, 0, {16, 1536, 1, 1}},
      {"blk.3.attn_q_a_norm_gate_up.weight", 98304, 0, {1536, 16, 1, 1}},
      {"blk.3.attn_q_b.weight", 5308416, 12, {1536, 6144, 1, 1}},
      {"blk.3.attn_v_b.weight", 1179648, 12, {512, 128, 32, 1}},
      {"blk.3.exp_probs_b.bias", 768, 0, {192, 1, 1, 1}},
      {"blk.3.ffn_down_exps.weight", 309657600, 14, {768, 2560, 192, 1}},
      {"blk.3.ffn_down_shexp.weight", 1612800, 14, {768, 2560, 1, 1}},
      {"blk.3.ffn_gate_exps.weight", 212336640, 12, {2560, 768, 192, 1}},
      {"blk.3.ffn_gate_inp.weight", 1966080, 0, {2560, 192, 1, 1}},
      {"blk.3.ffn_gate_shexp.weight", 1105920, 12, {2560, 768, 1, 1}},
      {"blk.3.ffn_norm.weight", 10240, 0, {2560, 1, 1, 1}},
      {"blk.3.ffn_norm_gate_down.weight", 163840, 0, {16, 2560, 1, 1}},
      {"blk.3.ffn_norm_gate_up.weight", 163840, 0, {2560, 16, 1, 1}},
      {"blk.3.ffn_up_exps.weight", 212336640, 12, {2560, 768, 192, 1}},
      {"blk.3.ffn_up_shexp.weight", 1105920, 12, {2560, 768, 1, 1}},
      {"blk.3.indexer.attn_k.weight", 184320, 12, {2560, 128, 1, 1}},
      {"blk.3.indexer.attn_q_b.weight", 7077888, 12, {1536, 8192, 1, 1}},
      {"blk.3.indexer.k_norm.weight", 512, 0, {128, 1, 1, 1}},
      {"blk.3.indexer.proj.weight", 92160, 12, {2560, 64, 1, 1}},
      {"blk.3.post_attention_norm.weight", 10240, 0, {2560, 1, 1, 1}},
      {"blk.3.post_attention_norm_gate_down.weight",
       163840,
       0,
       {16, 2560, 1, 1}},
      {"blk.3.post_attention_norm_gate_up.weight", 163840, 0, {2560, 16, 1, 1}},
      {"blk.3.post_ffw_norm.weight", 10240, 0, {2560, 1, 1, 1}},
      {"blk.3.post_ffw_norm_gate_down.weight", 163840, 0, {16, 2560, 1, 1}},
      {"blk.3.post_ffw_norm_gate_up.weight", 163840, 0, {2560, 16, 1, 1}},
      {"blk.32.attn_gate.weight", 5898240, 12, {2560, 4096, 1, 1}},
      {"blk.32.attn_k_b.weight", 1441792, 6, {128, 512, 32, 1}},
      {"blk.32.attn_kv_a_mqa.weight", 829440, 12, {2560, 576, 1, 1}},
      {"blk.32.attn_kv_a_norm.weight", 2048, 0, {512, 1, 1, 1}},
      {"blk.32.attn_kv_a_norm_gate_down.weight", 32768, 0, {16, 512, 1, 1}},
      {"blk.32.attn_kv_a_norm_gate_up.weight", 32768, 0, {512, 16, 1, 1}},
      {"blk.32.attn_norm.weight", 10240, 0, {2560, 1, 1, 1}},
      {"blk.32.attn_norm_gate_down.weight", 163840, 0, {16, 2560, 1, 1}},
      {"blk.32.attn_norm_gate_up.weight", 163840, 0, {2560, 16, 1, 1}},
      {"blk.32.attn_output.weight", 5898240, 12, {4096, 2560, 1, 1}},
      {"blk.32.attn_q_a.weight", 2211840, 12, {2560, 1536, 1, 1}},
      {"blk.32.attn_q_a_norm.weight", 6144, 0, {1536, 1, 1, 1}},
      {"blk.32.attn_q_a_norm_gate_down.weight", 98304, 0, {16, 1536, 1, 1}},
      {"blk.32.attn_q_a_norm_gate_up.weight", 98304, 0, {1536, 16, 1, 1}},
      {"blk.32.attn_q_b.weight", 5308416, 12, {1536, 6144, 1, 1}},
      {"blk.32.attn_v_b.weight", 1179648, 12, {512, 128, 32, 1}},
      {"blk.32.ffn_down.weight", 17203200, 14, {8192, 2560, 1, 1}},
      {"blk.32.ffn_gate.weight", 11796480, 12, {2560, 8192, 1, 1}},
      {"blk.32.ffn_norm.weight", 10240, 0, {2560, 1, 1, 1}},
      {"blk.32.ffn_norm_gate_down.weight", 163840, 0, {16, 2560, 1, 1}},
      {"blk.32.ffn_norm_gate_up.weight", 163840, 0, {2560, 16, 1, 1}},
      {"blk.32.ffn_up.weight", 11796480, 12, {2560, 8192, 1, 1}},
      {"blk.32.indexer.attn_k.weight", 184320, 12, {2560, 128, 1, 1}},
      {"blk.32.indexer.attn_q_b.weight", 7077888, 12, {1536, 8192, 1, 1}},
      {"blk.32.indexer.k_norm.weight", 512, 0, {128, 1, 1, 1}},
      {"blk.32.indexer.proj.weight", 92160, 12, {2560, 64, 1, 1}},
      {"blk.32.nextn.eh_proj.weight", 7372800, 12, {5120, 2560, 1, 1}},
      {"blk.32.nextn.embed_tokens.weight", 184688640, 12, {2560, 128256, 1, 1}},
      {"blk.32.nextn.enorm.weight", 10240, 0, {2560, 1, 1, 1}},
      {"blk.32.nextn.enorm_gate_down.weight", 163840, 0, {16, 2560, 1, 1}},
      {"blk.32.nextn.enorm_gate_up.weight", 163840, 0, {2560, 16, 1, 1}},
      {"blk.32.nextn.hnorm.weight", 10240, 0, {2560, 1, 1, 1}},
      {"blk.32.nextn.hnorm_gate_down.weight", 163840, 0, {16, 2560, 1, 1}},
      {"blk.32.nextn.hnorm_gate_up.weight", 163840, 0, {2560, 16, 1, 1}},
      {"blk.32.nextn.shared_head_head.weight",
       184688640,
       12,
       {2560, 128256, 1, 1}},
      {"blk.32.nextn.shared_head_norm.weight", 10240, 0, {2560, 1, 1, 1}},
      {"blk.32.nextn.shared_head_norm_gate_down.weight",
       163840,
       0,
       {16, 2560, 1, 1}},
      {"blk.32.nextn.shared_head_norm_gate_up.weight",
       163840,
       0,
       {2560, 16, 1, 1}},
      {"blk.32.post_attention_norm.weight", 10240, 0, {2560, 1, 1, 1}},
      {"blk.32.post_attention_norm_gate_down.weight",
       163840,
       0,
       {16, 2560, 1, 1}},
      {"blk.32.post_attention_norm_gate_up.weight",
       163840,
       0,
       {2560, 16, 1, 1}},
      {"blk.32.post_ffw_norm.weight", 10240, 0, {2560, 1, 1, 1}},
      {"blk.32.post_ffw_norm_gate_down.weight", 163840, 0, {16, 2560, 1, 1}},
      {"blk.32.post_ffw_norm_gate_up.weight", 163840, 0, {2560, 16, 1, 1}},
  };
  for (const auto& e : expected) {
    const std::string pattern(e.name);
    auto check = [&](const std::string& name) {
      const auto* t = reader.FindTensor(name);
      if (!t || !t->sized || !t->data || t->dimensions.size() > 4)
        fail(name);
      const bool mixed = name.ends_with(".attn_qkv.weight") ||
                         name.ends_with(".ffn_down_exps.weight") ||
                         name.ends_with(".ffn_down_shexp.weight");
      const int type = int(t->type);
      if (mixed && (type == 12 || type == 14) &&
          (e.type == 12 || e.type == 14)) {
        const auto bytes =
            e.bytes / (e.type == 12 ? 144 : 210) * (type == 12 ? 144 : 210);
        if (t->size_bytes != bytes)
          fail(name);
      } else if (type != e.type || t->size_bytes != e.bytes)
        fail(name);
      for (std::size_t d = 0; d < 4; ++d)
        if ((d < t->dimensions.size() ? t->dimensions[d] : 1) != e.dims[d])
          fail(name);
    };
    if (pattern.starts_with("blk.32.")) {
      if (mtp)
        check(pattern);
    } else if (pattern.starts_with("blk.1.")) {
      for (int l = 1; l < 32; ++l)
        if (l % 4 != 3)
          check("blk." + std::to_string(l) + pattern.substr(5));
    } else if (pattern.starts_with("blk.3.")) {
      for (int l = 3; l < 32; l += 4)
        check("blk." + std::to_string(l) + pattern.substr(5));
    } else
      check(pattern);
  }
}
}  // namespace gufo::models::gigachat4
