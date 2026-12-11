#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace gufo::models::gigachat4::native {
inline void Check(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
}
struct Buffer {
  void* data = nullptr;
  std::size_t bytes;
  explicit Buffer(std::size_t n) : bytes(n) { Check(hipMalloc(&data, n)); }
  ~Buffer() {
    if (data)
      (void)hipFree(data);
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept : data(other.data), bytes(other.bytes) {
    other.data = nullptr;
  }
  float* f() const { return static_cast<float*>(data); }
  std::int32_t* i() const { return static_cast<std::int32_t*>(data); }
  __half* h() const { return static_cast<__half*>(data); }
  void Load(std::ifstream& input, std::size_t offset) {
    input.clear();
    input.seekg(offset);
    std::vector<char> chunk(std::min<std::size_t>(bytes, 4 << 20));
    for (std::size_t pos = 0; pos < bytes; pos += chunk.size()) {
      const auto size = std::min(chunk.size(), bytes - pos);
      input.read(chunk.data(), size);
      if (!input)
        throw std::runtime_error("short read");
      Check(hipMemcpy(static_cast<char*>(data) + pos, chunk.data(), size,
                      hipMemcpyHostToDevice));
    }
  }
  void Write(const std::filesystem::path& path) const {
    std::vector<char> host(bytes);
    Check(hipMemcpy(host.data(), data, bytes, hipMemcpyDeviceToHost));
    std::ofstream output(path, std::ios::binary);
    output.write(host.data(), bytes);
    if (!output)
      throw std::runtime_error("write failed");
  }
};

}  // namespace gufo::models::gigachat4::native
