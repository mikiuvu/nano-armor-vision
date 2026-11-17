/**
 * @file test_defer_decode.cpp
 * @brief 双槽 defer-decode 的 VisionWorker 与 mock cviruntime 生命周期回归。
 */
#include "nano_armor_vision/vision_worker.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace nano_armor_vision;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int kWidth = 640;
constexpr int kHeight = 480;
constexpr std::size_t kImageBytes = static_cast<std::size_t>(kWidth) * kHeight * 3;
constexpr std::size_t kOutputElements =
    static_cast<std::size_t>(kArmorFeatureCount) * kArmorCandidateCount;

void Check(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

std::shared_ptr<const PpmImage> Image(int width = kWidth, int height = kHeight,
                                      std::size_t bytes = kImageBytes) {
  auto image = std::make_shared<PpmImage>();
  image->width = width;
  image->height = height;
  image->rgb.assign(bytes, 0);
  return image;
}

struct EventCounters {
  std::atomic<int> arms{0};
  std::atomic<int> releases{0};
};

VisionConfig Config(const std::string& model, EventCounters* counters = nullptr) {
  VisionConfig config;
  config.model_path = model;
  config.library_path = MOCK_CVIRUNTIME_PATH;
  config.width = kWidth;
  config.height = kHeight;
  config.decode.my_color = ArmorSelfColor::kBoth;
  config.pipeline_slots = 2;
  config.defer_decode_until_next_forward = true;
#ifdef NANO_ARMOR_VISION_DEFER_TEST_HOOKS
  if (counters != nullptr) {
    config.test_after_defer_arm = [counters] { ++counters->arms; };
    config.test_before_defer_release = [counters] { ++counters->releases; };
  }
#endif
  return config;
}

VisionRequest Request(std::uint64_t sequence, std::shared_ptr<const PpmImage> image) {
  VisionRequest request;
  request.stamp = sequence;
  request.sequence = sequence;
  request.image = std::move(image);
  request.verify_metadata = false;
  return request;
}

std::string Scratch(const std::string& name) {
  return (std::filesystem::temp_directory_path() /
          ("nav_defer_" + std::to_string(::getpid()) + "_" + name))
      .string();
}

std::vector<float> ZeroTensor() { return std::vector<float>(kOutputElements, 0.0f); }

std::size_t TraceCount(const std::string& path, const std::string& needle) {
  std::ifstream input(path);
  std::size_t count = 0;
  for (std::string line; std::getline(input, line);)
    if (line.find(needle) != std::string::npos) ++count;
  return count;
}

bool WaitForTrace(const std::string& path, const std::string& needle, std::size_t count) {
  const auto deadline = Clock::now() + std::chrono::seconds(8);
  while (Clock::now() < deadline) {
    if (TraceCount(path, needle) >= count) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return false;
}

bool WaitForCount(const std::atomic<int>& value, int count) {
  const auto deadline = Clock::now() + std::chrono::seconds(8);
  while (Clock::now() < deadline) {
    if (value.load(std::memory_order_acquire) >= count) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return false;
}

void WriteTensorFifo(const std::string& path, const std::vector<float>& tensor) {
  const auto deadline = Clock::now() + std::chrono::seconds(8);
  int descriptor = -1;
  while (Clock::now() < deadline) {
    descriptor = open(path.c_str(), O_WRONLY | O_NONBLOCK);
    if (descriptor >= 0) break;
    if (errno != ENXIO) throw std::runtime_error("open tensor fifo failed");
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  Check(descriptor >= 0, "tensor fifo reader did not appear");
  const auto* data = reinterpret_cast<const char*>(tensor.data());
  const std::size_t bytes = tensor.size() * sizeof(float);
  std::size_t written = 0;
  while (written < bytes) {
    Check(Clock::now() < deadline, "write tensor fifo timed out");
    const ssize_t count = write(descriptor, data + written, bytes - written);
    if (count > 0) {
      written += static_cast<std::size_t>(count);
    } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } else {
      close(descriptor);
      throw std::runtime_error("write tensor fifo failed");
    }
  }
  Check(close(descriptor) == 0, "close tensor fifo failed");
}

void WritePpm(const std::string& path, const std::shared_ptr<const PpmImage>& image) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  Check(static_cast<bool>(output), "open ppm failed");
  output << "P6\n" << image->width << ' ' << image->height << "\n255\n";
  output.write(reinterpret_cast<const char*>(image->rgb.data()),
               static_cast<std::streamsize>(image->rgb.size()));
  Check(static_cast<bool>(output), "write ppm failed");
}

void StartWriter(std::thread& writer, const std::string& fifo,
                 const std::string& mock_trace, int frames,
                 std::exception_ptr& error) {
  writer = std::thread([&, frames] {
    try {
      const auto tensor = ZeroTensor();
      for (int frame = 1; frame <= frames; ++frame) {
        Check(WaitForTrace(mock_trace, "forward", frame),
              "writer timed out waiting for forward " + std::to_string(frame));
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        WriteTensorFifo(fifo, tensor);
      }
    } catch (...) {
      error = std::current_exception();
    }
  });
}

std::optional<VisionResult> PollUntil(VisionWorker& worker, std::uint64_t stamp,
                                      int timeout_ms = 8000) {
  const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
  while (Clock::now() < deadline) {
    auto result = worker.poll(stamp + 1, 8000000);
    if (result && result->stamp == stamp) return result;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return std::nullopt;
}

void WaitForCompleted(VisionWorker& worker, std::uint64_t count) {
  const auto deadline = Clock::now() + std::chrono::seconds(8);
  while (Clock::now() < deadline) {
    if (worker.stats().completed >= count) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  throw std::runtime_error("timed out waiting for completed results");
}

struct Harness {
  std::string fifo;
  std::string mock_trace;
  std::string model;
  std::thread writer;
  std::exception_ptr writer_error;
  std::unique_ptr<VisionWorker> worker;

  explicit Harness(bool fail_second = false) {
    fifo = Scratch("tensor.fifo");
    mock_trace = Scratch("mock.trace");
    std::filesystem::remove(fifo);
    std::filesystem::remove(mock_trace);
    Check(mkfifo(fifo.c_str(), 0600) == 0, "mkfifo failed");
    setenv("NPU_RUNTIME_MOCK_TRACE", mock_trace.c_str(), 1);
    model = (fail_second ? "tensor-file-fail-second:" : "tensor-file:") + fifo;
  }

  ~Harness() {
    if (writer.joinable()) writer.join();
    worker.reset();
    unsetenv("NPU_RUNTIME_MOCK_TRACE");
    std::filesystem::remove(fifo);
    std::filesystem::remove(mock_trace);
  }
};

struct DecodeWaitRaceGate {
  std::mutex mutex;
  std::condition_variable wake;
  bool decode_wait_entered{false};
  bool release_attempted{false};
  bool open{false};
  bool unlocked_release_signaled{false};
  bool allow_unlocked_release_continue{false};

  void BeforeDecodeWait() {
    std::unique_lock<std::mutex> lock(mutex);
    decode_wait_entered = true;
    wake.notify_all();
    Check(wake.wait_for(lock, std::chrono::seconds(5), [&] { return open; }),
          "decode wait gate timed out");
  }

  void BeforeRelease() {
    std::lock_guard<std::mutex> lock(mutex);
    release_attempted = true;
    wake.notify_all();
  }

  void WaitForBoth() {
    std::unique_lock<std::mutex> lock(mutex);
    Check(wake.wait_for(lock, std::chrono::seconds(5),
                        [&] { return decode_wait_entered && release_attempted; }),
          "release/decode wait boundary not reached");
  }

  void AfterUnlockedRelease() {
    std::unique_lock<std::mutex> lock(mutex);
    unlocked_release_signaled = true;
    wake.notify_all();
    Check(wake.wait_for(lock, std::chrono::seconds(5),
                        [&] { return allow_unlocked_release_continue; }),
          "unlocked release continuation timed out");
  }

  void WaitForUnlockedWindow() {
    std::unique_lock<std::mutex> lock(mutex);
    Check(wake.wait_for(lock, std::chrono::seconds(5),
                        [&] {
                          return decode_wait_entered && release_attempted &&
                                 unlocked_release_signaled;
                        }),
          "unlocked release/decode wait boundary not reached");
  }

  void Open() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      open = true;
    }
    wake.notify_all();
  }

  void ContinueUnlockedRelease() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      allow_unlocked_release_continue = true;
    }
    wake.notify_all();
  }
};

void NormalTwoFrames() {
  Harness harness;
  EventCounters counters;
  StartWriter(harness.writer, harness.fifo, harness.mock_trace, 2, harness.writer_error);
  harness.worker = std::make_unique<VisionWorker>(Config(harness.model, &counters));
  auto first = Request(1, Image());
  auto second = Request(2, Image());
  Check(harness.worker->submit(first), "submit first");
  Check(WaitForTrace(harness.mock_trace, "forward", 1), "first forward");
  Check(harness.worker->submit(second), "submit second");
  auto first_result = PollUntil(*harness.worker, first.stamp);
  auto second_result = PollUntil(*harness.worker, second.stamp);
  harness.writer.join();
  if (harness.writer_error) std::rethrow_exception(harness.writer_error);
  Check(first_result && second_result, "normal two-frame result missing");
  Check(first_result->error.empty() && second_result->error.empty(), "normal two-frame error");
  Check(counters.arms.load() == 1, "normal run did not arm exactly once");
  Check(counters.releases.load() == 1, "normal run did not release exactly once");
}

void LastFrameAndEmptyQueue() {
  {
    Harness harness;
    EventCounters counters;
    StartWriter(harness.writer, harness.fifo, harness.mock_trace, 1, harness.writer_error);
    harness.worker = std::make_unique<VisionWorker>(Config(harness.model, &counters));
    auto request = Request(1, Image());
    Check(harness.worker->submit(request), "last submit");
    auto result = PollUntil(*harness.worker, request.stamp);
    harness.writer.join();
    if (harness.writer_error) std::rethrow_exception(harness.writer_error);
    Check(result.has_value(), "last frame result");
    Check(counters.arms.load() == 0, "last frame must not defer");
    harness.worker.reset();
  }
  {
    Harness harness;
    const auto begin = Clock::now();
    harness.worker = std::make_unique<VisionWorker>(Config(harness.model));
    harness.worker.reset();
    Check(Clock::now() - begin < std::chrono::seconds(2), "empty queue shutdown timeout");
  }
}

void InvalidNext(bool short_bytes) {
  Harness harness;
  EventCounters counters;
  StartWriter(harness.writer, harness.fifo, harness.mock_trace, 1, harness.writer_error);
  harness.worker = std::make_unique<VisionWorker>(Config(harness.model, &counters));
  auto first = Request(1, Image());
  auto invalid = short_bytes ? Request(2, Image(kWidth, kHeight, 1)) : Request(2, Image(320, 160));
  Check(harness.worker->submit(first), "invalid first submit");
  Check(WaitForTrace(harness.mock_trace, "forward", 1), "invalid first forward");
  Check(harness.worker->submit(invalid), "invalid next submit");
  WaitForCompleted(*harness.worker, 2);
  auto invalid_result = PollUntil(*harness.worker, invalid.stamp);
  harness.writer.join();
  if (harness.writer_error) std::rethrow_exception(harness.writer_error);
  Check(invalid_result.has_value(), "invalid-next result missing");
  Check(!invalid_result->error.empty(), "invalid next must report error");
  Check(counters.arms.load() == 1, "invalid next did not arm first frame");
  Check(counters.releases.load() >= 1, "invalid next did not release decode");
}

void ForwardFailure() {
  Harness harness(true);
  EventCounters counters;
  StartWriter(harness.writer, harness.fifo, harness.mock_trace, 1, harness.writer_error);
  harness.worker = std::make_unique<VisionWorker>(Config(harness.model, &counters));
  auto first = Request(1, Image());
  auto second = Request(2, Image());
  Check(harness.worker->submit(first), "forward-fail first submit");
  Check(WaitForTrace(harness.mock_trace, "forward", 1), "forward-fail first forward");
  Check(harness.worker->submit(second), "forward-fail second submit");
  WaitForCompleted(*harness.worker, 2);
  auto second_result = PollUntil(*harness.worker, second.stamp);
  harness.writer.join();
  if (harness.writer_error) std::rethrow_exception(harness.writer_error);
  Check(second_result.has_value(), "forward-fail result missing");
  Check(!second_result->error.empty(), "second forward must fail");
  Check(counters.releases.load() >= 1, "forward exception did not release");
}

void FileBackedNext() {
  Harness harness;
  EventCounters counters;
  const auto ppm_path = Scratch("file-next.ppm");
  WritePpm(ppm_path, Image());
  StartWriter(harness.writer, harness.fifo, harness.mock_trace, 2, harness.writer_error);
  harness.worker = std::make_unique<VisionWorker>(Config(harness.model, &counters));
  auto first = Request(1, Image());
  auto second = Request(2, nullptr);
  second.image_path = ppm_path;
  Check(harness.worker->submit(first), "file-next first submit");
  Check(WaitForTrace(harness.mock_trace, "forward", 1), "file-next first forward");
  Check(harness.worker->submit(second), "file-next second submit");
  WaitForCompleted(*harness.worker, 2);
  auto second_result = PollUntil(*harness.worker, second.stamp);
  harness.writer.join();
  if (harness.writer_error) std::rethrow_exception(harness.writer_error);
  Check(second_result.has_value(), "file-next result missing");
  Check(second_result->error.empty(), "file-next result error");
  Check(counters.arms.load() == 0, "file-backed next must not arm defer");
  std::filesystem::remove(ppm_path);
}

void ReleaseWaitRace(bool unlocked_control) {
  Harness harness;
  EventCounters counters;
  StartWriter(harness.writer, harness.fifo, harness.mock_trace, 2, harness.writer_error);
  DecodeWaitRaceGate gate;
  auto config = Config(harness.model, &counters);
  config.test_pause_decode_wait_sequence = 1;
  config.test_before_decode_wait = [&] { gate.BeforeDecodeWait(); };
  config.test_before_defer_release = [&] {
    ++counters.releases;
    gate.BeforeRelease();
  };
  config.test_after_unlocked_defer_release = [&] { gate.AfterUnlockedRelease(); };
  config.test_unlocked_defer_release = unlocked_control;
  harness.worker = std::make_unique<VisionWorker>(config);
  auto first = Request(1, Image());
  auto second = Request(2, Image());
  Check(harness.worker->submit(first), "race first submit");
  Check(WaitForTrace(harness.mock_trace, "forward", 1), "race first forward");
  Check(harness.worker->submit(second), "race second submit");

  if (unlocked_control) {
    gate.WaitForUnlockedWindow();
    gate.Open();
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    Check(harness.worker->stats().completed < 2, "unlocked negative control unexpectedly completed");
    gate.ContinueUnlockedRelease();
    harness.worker.reset();
  } else {
    gate.WaitForBoth();
    gate.Open();
    WaitForCompleted(*harness.worker, 2);
    auto second_result = PollUntil(*harness.worker, second.stamp);
    Check(second_result.has_value() && second_result->error.empty(), "locked release result missing");
    harness.worker.reset();
  }
  harness.writer.join();
  if (harness.writer_error) std::rethrow_exception(harness.writer_error);
  Check(counters.arms.load() == 1, "race did not arm sequence 1");
  Check(counters.releases.load() == 1, "race release count mismatch");
}

void DecodeFailure() {
  Harness harness;
  StartWriter(harness.writer, harness.fifo, harness.mock_trace, 2, harness.writer_error);
  auto config = Config(harness.model);
  config.test_throw_decode_sequence = 1;
  harness.worker = std::make_unique<VisionWorker>(config);
  auto first = Request(1, Image());
  auto second = Request(2, Image());
  Check(harness.worker->submit(first), "decode-fail first submit");
  Check(WaitForTrace(harness.mock_trace, "forward", 1), "decode-fail first forward");
  Check(harness.worker->submit(second), "decode-fail second submit");
  WaitForCompleted(*harness.worker, 1);
  auto first_result = PollUntil(*harness.worker, first.stamp);
  WaitForCompleted(*harness.worker, 2);
  auto second_result = PollUntil(*harness.worker, second.stamp);
  harness.writer.join();
  if (harness.writer_error) std::rethrow_exception(harness.writer_error);
  Check(first_result && second_result, "decode-fail result missing");
  Check(first_result->error == "test decode failure", "decode exception not surfaced");
  Check(second_result->error.empty(), "second decode should succeed");
  Check(harness.worker->stats().fatal == 0, "per-job decode exception must not become fatal");
}

void NoFreeSlot() {
  Harness harness;
  EventCounters counters;
  StartWriter(harness.writer, harness.fifo, harness.mock_trace, 3, harness.writer_error);
  auto config = Config(harness.model, &counters);
  config.test_decode_delay_ms = 200;
  harness.worker = std::make_unique<VisionWorker>(config);
  auto first = Request(1, Image());
  auto second = Request(2, Image());
  auto third = Request(3, Image());
  Check(harness.worker->submit(first), "no-slot first submit");
  Check(WaitForTrace(harness.mock_trace, "forward", 1), "no-slot first forward");
  Check(harness.worker->submit(second), "no-slot second submit");
  Check(WaitForTrace(harness.mock_trace, "forward", 2), "no-slot second forward");
  Check(harness.worker->submit(third), "no-slot third submit");
  auto first_result = PollUntil(*harness.worker, first.stamp);
  auto second_result = PollUntil(*harness.worker, second.stamp);
  auto third_result = PollUntil(*harness.worker, third.stamp);
  harness.writer.join();
  if (harness.writer_error) std::rethrow_exception(harness.writer_error);
  Check(first_result && second_result && third_result, "no-slot result missing");
  Check(counters.arms.load() == 1, "no-free-slot path armed another defer unexpectedly");
}

void StopWhileArmed() {
  Harness harness;
  EventCounters counters;
  StartWriter(harness.writer, harness.fifo, harness.mock_trace, 1, harness.writer_error);
  auto config = Config(harness.model, &counters);
  config.test_defer_arm_delay_ms = 300;
  harness.worker = std::make_unique<VisionWorker>(config);
  auto first = Request(1, Image());
  auto second = Request(2, Image());
  Check(harness.worker->submit(first), "stop first submit");
  Check(WaitForTrace(harness.mock_trace, "forward", 1), "stop first forward");
  Check(harness.worker->submit(second), "stop second submit");
  Check(WaitForCount(counters.arms, 1), "stop did not reach arm");
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  const auto begin = Clock::now();
  harness.worker.reset();
  const auto elapsed = Clock::now() - begin;
  Check(elapsed < std::chrono::seconds(2), "stop-while-armed timeout");
  harness.writer.join();
  Check(counters.releases.load() >= 1, "stop did not release deferred permit");
}

void FatalWhileArmed() {
  Harness harness;
  EventCounters counters;
  StartWriter(harness.writer, harness.fifo, harness.mock_trace, 1, harness.writer_error);
  auto config = Config(harness.model, &counters);
  config.test_throw_after_defer_arm = true;
  harness.worker = std::make_unique<VisionWorker>(config);
  auto first = Request(1, Image());
  auto second = Request(2, Image());
  Check(harness.worker->submit(first), "fatal first submit");
  Check(WaitForTrace(harness.mock_trace, "forward", 1), "fatal first forward");
  Check(harness.worker->submit(second), "fatal second submit");
  const auto deadline = Clock::now() + std::chrono::seconds(2);
  while (Clock::now() < deadline && harness.worker->stats().fatal == 0)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  Check(harness.worker->stats().fatal >= 1, "fatal path not entered");
  const auto begin = Clock::now();
  harness.worker.reset();
  const auto elapsed = Clock::now() - begin;
  Check(elapsed < std::chrono::seconds(2), "fatal-while-armed timeout");
  harness.writer.join();
  Check(counters.arms.load() >= 1, "fatal did not reach arm");
  Check(counters.releases.load() >= 1, "fatal did not release deferred permit");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Check(argc == 2, "test case required");
    const std::string test = argv[1];
    if (test == "normal") NormalTwoFrames();
    else if (test == "last_empty") LastFrameAndEmptyQueue();
    else if (test == "invalid_next") InvalidNext(false);
    else if (test == "begin_infer_validation_reject") InvalidNext(true);
    else if (test == "forward_failure") ForwardFailure();
    else if (test == "file_backed_next") FileBackedNext();
    else if (test == "release_wait_race_locked") ReleaseWaitRace(false);
    else if (test == "release_wait_race_unlocked_control") ReleaseWaitRace(true);
    else if (test == "decode_failure") DecodeFailure();
    else if (test == "no_free_slot") NoFreeSlot();
    else if (test == "stop") StopWhileArmed();
    else if (test == "fatal") FatalWhileArmed();
    else throw std::runtime_error("unknown test case: " + test);
    std::cout << "PASS " << test << std::endl;
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << std::endl;
    return 1;
  }
}
