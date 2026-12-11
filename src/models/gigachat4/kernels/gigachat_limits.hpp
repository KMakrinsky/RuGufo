#pragma once
namespace gufo::models::gigachat4 {
// 64K occupied context plus an incremental prompt and generation budget.
inline constexpr int kMaxContext = 73728;
inline constexpr int kSelectedKeys = 2048;
}  // namespace gufo::models::gigachat4
