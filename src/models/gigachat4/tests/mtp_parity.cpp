// Opt-in full-model scalar/batched continuation diagnostic. No tensor dumps.
#include <cstring>

#include "src/models/gigachat4/native/engine.hpp"

using namespace gufo::models::gigachat4::native;

static std::vector<int> ReadIds(const char* path) {
  std::ifstream file(path);
  std::vector<int> result;
  int id;
  while (file >> id)
    result.push_back(id);
  if (!file.eof() || result.empty())
    throw std::runtime_error("invalid token fixture");
  return result;
}

struct Snapshot {
  struct Entry {
    Buffer* target;
    Buffer saved;
    explicit Entry(Buffer& b) : target(&b), saved(b.bytes) {}
  };
  std::vector<std::unique_ptr<Entry>> entries;
  explicit Snapshot(NativeModel& model) {
    for (int l = 0; l < 32; ++l)
      for (auto* b : {&model.states[l]->state, &model.states[l]->history,
                      &model.states[l]->keys, &model.states[l]->index})
        entries.push_back(std::make_unique<Entry>(*b));
  }
  void Copy(NativeModel& model, bool restore) {
    for (auto& e : entries)
      Check(hipMemcpyAsync(restore ? e->target->data : e->saved.data,
                           restore ? e->saved.data : e->target->data,
                           e->saved.bytes, hipMemcpyDeviceToDevice,
                           model.stream));
    Check(hipStreamSynchronize(model.stream));
  }
  int Compare(NativeModel& model) {
    Check(hipStreamSynchronize(model.stream));
    int differing = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
      const auto& e = entries[i];
      std::vector<char> a(e->saved.bytes), b(e->saved.bytes);
      Check(
          hipMemcpy(a.data(), e->saved.data, a.size(), hipMemcpyDeviceToHost));
      Check(hipMemcpy(b.data(), e->target->data, b.size(),
                      hipMemcpyDeviceToHost));
      if (a != b) {
        if (differing < 8)
          std::cout << "state_difference layer=" << i / 4
                    << " component=" << i % 4 << '\n';
        ++differing;
      }
    }
    return differing;
  }
};

int main(int argc, char** argv) try {
  if (argc != 4 && argc != 5)
    return 77;
  const auto prompt = ReadIds(argv[2]), continuation = ReadIds(argv[3]);
  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(argv[1], &error);
  if (!reader)
    throw std::runtime_error(error);
  NativeModel model(*reader, int(prompt.size() + continuation.size() + 16),
                    true);
  model.fused_sparse = true;
  if (argc == 5) {
    model.out = argv[4];
    std::filesystem::create_directories(model.out);
  }
  for (std::size_t p = 0; p < prompt.size(); p += B) {
    const auto end = std::min(p + B, prompt.size());
    model.Forward({prompt.begin() + p, prompt.begin() + end}, int(p), -1);
  }
  Snapshot before(model), scalar_after(model);
  const auto count = std::min<std::size_t>(64, continuation.size());
  for (std::size_t i = 0; i < count; i += 4) {
    const int n = int(std::min<std::size_t>(4, count - i));
    before.Copy(model, false);
    std::vector<float> scalar(std::size_t(n) * V), batched(scalar.size());
    for (int row = 0; row < n; ++row) {
      model.Forward({continuation[i + row]}, int(prompt.size() + i + row),
                    argc == 5 ? int(i * 2 + row) : -1);
      Check(hipMemcpy(scalar.data() + row * V, model.logits.data, V * 4,
                      hipMemcpyDeviceToHost));
    }
    scalar_after.Copy(model, false);
    before.Copy(model, true);
    model.Forward({continuation.begin() + i, continuation.begin() + i + n},
                  int(prompt.size() + i), argc == 5 ? int(i * 2 + n) : -1,
                  true);
    Check(hipMemcpy(batched.data(), model.batch_logits.data, batched.size() * 4,
                    hipMemcpyDeviceToHost));
    for (int row = 0; row < n; ++row) {
      const auto a = scalar.begin() + row * V, b = batched.begin() + row * V;
      const int sa = int(std::max_element(a, a + V) - a);
      const int sb = int(std::max_element(b, b + V) - b);
      double err = 0, den = 0;
      float mx = 0;
      for (int t = 0; t < V; ++t) {
        const double delta = a[t] - b[t];
        err += delta * delta;
        den += double(a[t]) * a[t];
        mx = std::max(mx, float(std::abs(delta)));
      }
      std::cout << "row=" << i + row << " scalar=" << sa << " batch=" << sb
                << " relative_l2=" << std::sqrt(err / den) << " max_abs=" << mx
                << '\n';
    }
    const int differences = scalar_after.Compare(model);
    std::cout << "group=" << i << " state_buffers_differ=" << differences
              << std::endl;
    if (differences || std::memcmp(scalar.data(), batched.data(),
                                   scalar.size() * sizeof(float)))
      return 1;
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
