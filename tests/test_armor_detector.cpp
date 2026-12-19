/**
 * @file test_armor_detector.cpp
 * @brief NpuArmorDetector 的宿主回归测试：用伪 libcviruntime.so 走真实 CVI_NN_* ABI，覆盖
 *        uint8/bf16/fp32 三种输入的多帧复用、逐帧输入平面校验、颜色过滤与类别解码、关键点还原、
 *        返回结果与输出 lease 隔离、两阶段 token 生命周期与跨线程交接、双实例并发槽、非法图像
 *        与解码参数的前置拒绝、前向和输出指针失败后的清理，以及 tensor-file 场景。
 * @note 伪库在 CVI_NN_Forward 内独立复算全部输入元素（u8 原始值、bf16 高 16 位截断、fp32 除以
 *       255），不调用生产预处理与转换表；期望的检测结果按坐标与得分字面量独立给出。
 */
#include "nano_armor_vision/armor_detector.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

using namespace nano_armor_vision;

static_assert(!std::is_copy_constructible_v<NpuArmorDetector>);
static_assert(!std::is_move_constructible_v<NpuArmorDetector>);
static_assert(std::is_nothrow_destructible_v<NpuArmorDetector>);
using InferenceToken = NpuArmorDetector::InferenceToken;
static_assert(std::is_nothrow_move_constructible_v<InferenceToken>);
static_assert(!std::is_copy_constructible_v<InferenceToken>);
static_assert(!std::is_copy_assignable_v<InferenceToken>);
static_assert(!std::is_move_assignable_v<InferenceToken>);

namespace {
std::string trace_path;

void Require(bool condition, const char *message) {
  if (!condition) throw std::runtime_error(message);
}

std::vector<std::string> Trace() {
  std::ifstream in(trace_path);
  Require(in.good(), "cannot read trace");
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(in, line)) lines.push_back(line);
  return lines;
}

std::size_t Count(const std::vector<std::string> &lines, const std::string &prefix) {
  return static_cast<std::size_t>(std::count_if(lines.begin(), lines.end(),
      [&](const std::string &line) { return line.rfind(prefix, 0) == 0; }));
}

void ClearTrace() {
  std::ofstream out(trace_path, std::ios::trunc);
  Require(out.good(), "cannot clear trace");
}

void CheckLifetime(std::size_t forwards, std::size_t registrations = 1,
                   std::size_t cleanups = 1, std::size_t unloads = 1) {
  const auto lines = Trace();
  Require(Count(lines, "register:") == registrations, "registration count");
  Require(Count(lines, "forward") == forwards, "forward count");
  Require(Count(lines, "cleanup:") == cleanups && Count(lines, "unload") == unloads,
          "release count");
  Require(unloads == 0 ||
              (lines.size() >= 2 && lines.back() == "unload" &&
               lines[lines.size() - 2].rfind("cleanup:", 0) == 0),
          "cleanup before actual unload");
}

std::vector<uint8_t> PatternImage() {
  std::vector<uint8_t> image(640u * 480u * 3u);
  for (std::size_t y = 0; y < 480; ++y)
    for (std::size_t x = 0; x < 640; ++x)
      for (std::size_t c = 0; c < 3; ++c)
        image[(y * 640 + x) * 3 + c] = static_cast<uint8_t>((x + 3 * y + 71 * c) % 256);
  return image;
}

std::vector<uint8_t> SmallImage() {
  std::vector<uint8_t> image(320u * 160u * 3u);
  for (std::size_t i = 0; i < image.size(); i += 3) {
    image[i] = 17;
    image[i + 1] = 89;
    image[i + 2] = 203;
  }
  return image;
}

void CheckDetection(const ArmorDetection &d, int index, bool small) {
  Require(d.class_id == (index == 0 ? 1 : 3), "class id");
  Require(d.color_id == index && d.size == (index == 0 ? 1 : 0), "color/size");
  const float expected_score = (index == 0 ? 0.9f : 0.8f) + (small ? 0.05f : 0.0f);
  Require(std::abs(d.score - expected_score) < 1e-6f, "score copied from current frame");
  // 期望的原图坐标按字面量独立给出，不调用生产 letterbox 与点还原辅助函数。
  const float left = small ? (index == 0 ? 20.0f : 150.0f) : (index == 0 ? 40.0f : 300.0f);
  const float top = small ? (index == 0 ? 10.0f : 60.0f) : (index == 0 ? 100.0f : 200.0f);
  const float width = small ? 30.0f : 60.0f;
  const float height = small ? 20.0f : 40.0f;
  const std::array<ArmorPoint, 4> points{{{left, top}, {left, top + height},
      {left + width, top + height}, {left + width, top}}};
  for (std::size_t p = 0; p < points.size(); ++p) {
    Require(d.points[p].x == points[p].x && d.points[p].y == points[p].y,
            "original coordinates and raw corner order");
  }
  Require(d.left == left && d.top == top && d.width == width + 1 && d.height == height + 1,
          "original bounding box");
}

void CheckFrame(const NpuArmorFrameResult &result, bool small, bool filtered) {
  Require(result.decoded.ok && result.decoded.error.empty(), "decode success");
  Require(result.decoded.detections.size() == (filtered ? 1u : 2u), "nonempty detections");
  for (double ms : result.stage_ms) Require(std::isfinite(ms) && ms >= 0, "measured stage ms");
  Require(result.stage_ms[2] == 0.0, "no explicit output copy");
  if (filtered) {
    CheckDetection(result.decoded.detections[0], 1, small);
  } else {
    CheckDetection(result.decoded.detections[0], 0, small);
    CheckDetection(result.decoded.detections[1], 1, small);
  }
}

void TestDtype(const char *scenario) {
  ClearTrace();
  const auto pattern = PatternImage();
  const auto small = SmallImage();
  {
    NpuArmorDetector detector(scenario, MOCK_CVIRUNTIME_PATH);
    ArmorDecodeOptions options;
    const auto first = detector.detect({pattern.data(), 640, 480}, pattern.size(), options);
    CheckFrame(first, false, false);
    options.tensor_length = 132300;
    const auto second = detector.detect({small.data(), 320, 160}, small.size(), options);
    CheckFrame(second, true, false);
    CheckFrame(first, false, false);
    options.my_color = ArmorSelfColor::kBlue;
    const auto third = detector.detect({small.data(), 320, 160}, small.size(), options);
    CheckFrame(third, true, true);
    CheckFrame(first, false, false);
    CheckFrame(second, true, false);
    Require(Count(Trace(), "cleanup:") == 0 && Count(Trace(), "unload") == 0,
            "resources live across frames");
  }
  CheckLifetime(3);
  Require(Count(Trace(), "input_verified:921600") == 3, "all input elements checked per frame");
  Require(Count(Trace(), "input_mismatch") == 0, "no preprocessing mismatch");
}

void CheckRejected(const NpuArmorFrameResult &result) {
  Require(!result.decoded.ok && !result.decoded.error.empty() && result.decoded.detections.empty(),
          "invalid request carries decode error");
  for (double ms : result.stage_ms) Require(ms == -1, "no stage executed for invalid request");
  Require(Count(Trace(), "forward") == 0 && Count(Trace(), "tensor_ptr") == 0,
          "invalid request rejected before touching tensors or forward");
}

void TestInvalidRequests() {
  ClearTrace();
  const auto pixels = PatternImage();
  const ArmorImage image{pixels.data(), 640, 480};
  {
    NpuArmorDetector detector("detector-u8", MOCK_CVIRUNTIME_PATH);
    const auto invalid_start = detector.beginInfer({nullptr, 640, 480}, pixels.size(), {});
    Require(!invalid_start.validation.ok && !invalid_start.validation.error.empty(),
            "beginInfer reports validation error");
    Require(!invalid_start.token, "invalid beginInfer returns no token");
    for (double ms : invalid_start.stage_ms) Require(ms == -1, "invalid begin has no stages");
    Require(Count(Trace(), "forward") == 0 && Count(Trace(), "tensor_ptr") == 0,
            "invalid begin rejected before tensor or forward");
    auto reject = [&](const ArmorImage &im, std::size_t bytes, ArmorDecodeOptions options = {}) {
      CheckRejected(detector.detect(im, bytes, options));
    };
    reject({nullptr, 640, 480}, pixels.size());
    reject({pixels.data(), 0, 480}, pixels.size());
    reject({pixels.data(), 640, -1}, pixels.size());
    reject(image, pixels.size() - 1);
    reject(image, pixels.size() + 1);
    reject({pixels.data(), std::numeric_limits<int>::max(), std::numeric_limits<int>::max()},
           pixels.size());
    ArmorDecodeOptions options;
    options.features = 20;
    reject(image, pixels.size(), options);
    options = {};
    for (int count : {0, -1, 6299, 6301}) {
      options.candidates = count;
      reject(image, pixels.size(), options);
    }
    options = {};
    for (std::size_t length : {132299u, 132301u}) {
      options.tensor_length = length;
      reject(image, pixels.size(), options);
    }
    for (float invalid : {std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity(), -0.1f, 1.1f}) {
      options = {};
      options.score_threshold = invalid;
      reject(image, pixels.size(), options);
      options = {};
      options.nms_threshold = invalid;
      reject(image, pixels.size(), options);
    }
    options = {};
    options.my_color = static_cast<ArmorSelfColor>(42);
    reject(image, pixels.size(), options);
    // 非法调用不得污染可复用的模型。
    CheckFrame(detector.detect(image, pixels.size(), {}), false, false);
  }
  CheckLifetime(1);
}

template <typename F>
void RequireRuntimeError(F &&operation, const char *expected) {
  bool threw = false;
  try { operation(); } catch (const std::runtime_error &error) {
    threw = true;
    Require(std::string(error.what()).find(expected) != std::string::npos,
            "runtime diagnostic propagated");
  }
  Require(threw, "runtime operation must throw");
}

template <typename F>
void RequireLogicError(F &&operation, const char *expected) {
  bool threw = false;
  try {
    operation();
  } catch (const std::logic_error &error) {
    threw = true;
    Require(std::string(error.what()).find(expected) != std::string::npos,
            "logic diagnostic propagated");
  }
  Require(threw, "logic error must be thrown");
}

void TestForwardFailure() {
  ClearTrace();
  const auto pixels = PatternImage();
  {
    NpuArmorDetector detector("detector-forward-fail", MOCK_CVIRUNTIME_PATH);
    RequireRuntimeError(
        [&] { detector.detect({pixels.data(), 640, 480}, pixels.size(), {}); },
        "Forward returned");
    RequireRuntimeError(
        [&] { detector.detect({pixels.data(), 640, 480}, pixels.size(), {}); },
        "Forward returned");
    Require(Count(Trace(), "forward") == 2, "forward failure releases lease for retry");
    Require(Count(Trace(), "cleanup:") == 0, "forward error leaves model owned");
  }
  CheckLifetime(2);
}

void TestOutputPointerFailure() {
  ClearTrace();
  const auto pixels = PatternImage();
  {
    NpuArmorDetector detector("null-output-ptr", MOCK_CVIRUNTIME_PATH);
    RequireRuntimeError(
        [&] { detector.detect({pixels.data(), 640, 480}, pixels.size(), {}); },
        "output tensor pointer is null");
    RequireRuntimeError(
        [&] { detector.detect({pixels.data(), 640, 480}, pixels.size(), {}); },
        "output tensor pointer is null");
    Require(Count(Trace(), "forward") == 2, "output pointer error releases lease for retry");
    Require(Count(Trace(), "cleanup:") == 0, "output pointer error leaves model owned");
  }
  CheckLifetime(2);
}

void WriteTensor(const std::string &path, const std::vector<float> &tensor, bool short_file = false) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char *>(tensor.data()),
            static_cast<std::streamsize>(tensor.size() * sizeof(float)) - (short_file ? 1 : 0));
  Require(out.good(), "write raw tensor fixture");
}

void TestTensorFile() {
  ClearTrace();
  const std::string tensor_path = trace_path + ".f32";
  Require(!tensor_path.empty() && tensor_path.front() == '/', "absolute tensor fixture path");
  std::vector<float> tensor(21u * 6300u, 0.0f);
  tensor[0] = 1.0f;
  tensor[5u * 6300u] = 0.9f;
  const float points[8] = {40, 100, 40, 140, 100, 140, 100, 100};
  for (std::size_t p = 0; p < 8; ++p) tensor[(13 + p) * 6300] = points[p];
  const std::vector<uint8_t> black(640u * 480u * 3u, 0);
  {
    NpuArmorDetector detector("tensor-file:" + tensor_path, MOCK_CVIRUNTIME_PATH);
    // 过短与带尾字节的文件都经真实 Forward ABI 失败，随后写入合法文件即可恢复。
    WriteTensor(tensor_path, tensor, true);
    RequireRuntimeError(
        [&] { detector.detect({black.data(), 640, 480}, black.size(), {}); },
        "Forward returned");
    WriteTensor(tensor_path, tensor);
    { std::ofstream out(tensor_path, std::ios::binary | std::ios::app); out.put('x'); }
    RequireRuntimeError(
        [&] { detector.detect({black.data(), 640, 480}, black.size(), {}); },
        "Forward returned");
    WriteTensor(tensor_path, tensor);
    const auto result = detector.detect({black.data(), 640, 480}, black.size(), {});
    Require(result.decoded.ok && result.decoded.detections.size() == 1, "tensor file decoded");
    CheckDetection(result.decoded.detections[0], 0, false);
    for (double ms : result.stage_ms) Require(ms >= 0 && std::isfinite(ms), "tensor file stages");
    // 全零输出是合法结果：ok=true 且没有检测，不补造目标。
    WriteTensor(tensor_path, std::vector<float>(tensor.size(), 0.0f));
    const auto empty = detector.detect({black.data(), 640, 480}, black.size(), {});
    Require(empty.decoded.ok && empty.decoded.error.empty() && empty.decoded.detections.empty(),
            "zero tensor decodes to no detections");
  }
  CheckLifetime(4);
  Require(Count(Trace(), "input_verified:") == 0, "tensor-file bypasses pattern check");
  ClearTrace();
  {
    // trace_path 是普通文件，因此它下面不可能存在该子路径。
    NpuArmorDetector detector("tensor-file:" + trace_path + "/missing.f32", MOCK_CVIRUNTIME_PATH);
    RequireRuntimeError(
        [&] { detector.detect({black.data(), 640, 480}, black.size(), {}); },
        "Forward returned");
  }
  CheckLifetime(1);
}

void RequireSameDetections(const ArmorDecodeResult &left, const ArmorDecodeResult &right) {
  Require(left.ok == right.ok && left.error == right.error, "decode status equivalence");
  Require(left.detections.size() == right.detections.size(), "detection count equivalence");
  for (std::size_t i = 0; i < left.detections.size(); ++i) {
    const ArmorDetection &a = left.detections[i];
    const ArmorDetection &b = right.detections[i];
    Require(a.class_id == b.class_id && a.color_id == b.color_id && a.size == b.size &&
                a.score == b.score && a.left == b.left && a.top == b.top &&
                a.width == b.width && a.height == b.height,
            "detection metadata equivalence");
    for (std::size_t p = 0; p < a.points.size(); ++p) {
      Require(a.points[p].x == b.points[p].x && a.points[p].y == b.points[p].y,
              "detection point equivalence");
    }
  }
}

void TestTwoStageEquivalent() {
  ClearTrace();
  const auto pixels = PatternImage();
  {
    NpuArmorDetector synchronous("detector-u8", MOCK_CVIRUNTIME_PATH);
    NpuArmorDetector staged("detector-u8", MOCK_CVIRUNTIME_PATH);
    const auto sync_result =
        synchronous.detect({pixels.data(), 640, 480}, pixels.size(), {});
    auto start = staged.beginInfer({pixels.data(), 640, 480}, pixels.size(), {});
    Require(start.validation.ok && start.validation.error.empty(), "begin validation");
    Require(start.token && static_cast<bool>(*start.token), "begin returns live token");
    Require(start.stage_ms[0] >= 0.0 && start.stage_ms[1] >= 0.0 &&
                start.stage_ms[2] == -1.0 && start.stage_ms[3] == -1.0,
            "begin reports only completed stages");
    const std::size_t pointers_before_finish = Count(Trace(), "tensor_ptr");
    InferenceToken handoff(std::move(*start.token));
    start.token.reset();
    const auto staged_result = staged.finishInfer(std::move(handoff));
    Require(Count(Trace(), "tensor_ptr") == pointers_before_finish,
            "finish does not access runtime tensor API");
    CheckFrame(sync_result, false, false);
    CheckFrame(staged_result, false, false);
    RequireSameDetections(sync_result.decoded, staged_result.decoded);
    for (double ms : staged_result.stage_ms) {
      Require(std::isfinite(ms) && ms >= 0.0, "staged run reports all stages");
    }
    Require(staged_result.stage_ms[2] == 0.0, "staged output_copy is zero");
  }
  CheckLifetime(2, 2, 2, 1);
}

void TestBusyPreservesOutput() {
  ClearTrace();
  const auto pixels = PatternImage();
  const auto small = SmallImage();
  {
    NpuArmorDetector detector("detector-u8", MOCK_CVIRUNTIME_PATH);
    auto first = detector.beginInfer({pixels.data(), 640, 480}, pixels.size(), {});
    Require(first.token && static_cast<bool>(*first.token), "first acquire succeeds");
    const auto before = Trace();
    Require(Count(before, "forward") == 1 && Count(before, "tensor_ptr") == 2,
            "begin captures input and output pointers once");
    RequireLogicError(
        [&] {
          (void)detector.beginInfer({small.data(), 320, 160}, small.size(), {});
        },
        "unfinished inference token");
    RequireLogicError(
        [&] { (void)detector.detect({small.data(), 320, 160}, small.size(), {}); },
        "unfinished inference token");
    const auto after = Trace();
    Require(Count(after, "forward") == Count(before, "forward") &&
                Count(after, "tensor_ptr") == Count(before, "tensor_ptr"),
            "busy rejection does not touch runtime tensors");
    Require(static_cast<bool>(*first.token), "busy rejection preserves first token");
    CheckFrame(detector.finishInfer(std::move(*first.token)), false, false);
  }
  CheckLifetime(1);
}

void TestWrongOwnerDoesNotMoveToken() {
  ClearTrace();
  const auto pixels = PatternImage();
  {
    NpuArmorDetector owner("detector-u8", MOCK_CVIRUNTIME_PATH);
    NpuArmorDetector other("detector-bf16", MOCK_CVIRUNTIME_PATH);
    auto owner_start = owner.beginInfer({pixels.data(), 640, 480}, pixels.size(), {});
    auto other_start = other.beginInfer({pixels.data(), 640, 480}, pixels.size(), {});
    Require(owner_start.token && other_start.token, "both slots acquired");
    RequireLogicError(
        [&] { (void)other.finishInfer(std::move(*owner_start.token)); },
        "another detector");
    Require(owner_start.token && static_cast<bool>(*owner_start.token),
            "wrong-owner call leaves token live");
    Require(other_start.token && static_cast<bool>(*other_start.token),
            "wrong-owner call leaves receiving token live");
    RequireLogicError(
        [&] {
          (void)owner.beginInfer({pixels.data(), 640, 480}, pixels.size(), {});
        },
        "unfinished inference token");
    CheckFrame(owner.finishInfer(std::move(*owner_start.token)), false, false);
    CheckFrame(other.finishInfer(std::move(*other_start.token)), false, false);
  }
  CheckLifetime(2, 2, 2, 1);
}

void TestTokenAbandonAndRepeat() {
  ClearTrace();
  const auto pixels = PatternImage();
  const auto small = SmallImage();
  {
    NpuArmorDetector detector("detector-u8", MOCK_CVIRUNTIME_PATH);
    auto abandoned =
        detector.beginInfer({pixels.data(), 640, 480}, pixels.size(), {});
    Require(abandoned.token.has_value(), "abandoning run acquired token");
    abandoned.token.reset();
    CheckFrame(detector.detect({small.data(), 320, 160}, small.size(), {}), true, false);

    auto consumed =
        detector.beginInfer({small.data(), 320, 160}, small.size(), {});
    CheckFrame(detector.finishInfer(std::move(*consumed.token)), true, false);
    Require(!*consumed.token, "finish empties moved-from token");
    RequireLogicError(
        [&] { (void)detector.finishInfer(std::move(*consumed.token)); },
        "non-empty inference token");
  }
  CheckLifetime(3);
}

void TestTokenOutlivesDetector() {
  ClearTrace();
  const auto pixels = PatternImage();
  std::optional<InferenceToken> survivor;
  {
    NpuArmorDetector detector("detector-u8", MOCK_CVIRUNTIME_PATH);
    auto start = detector.beginInfer({pixels.data(), 640, 480}, pixels.size(), {});
    survivor.emplace(std::move(*start.token));
    start.token.reset();
    Require(survivor && static_cast<bool>(*survivor), "token moved outside detector scope");
  }
  Require(Count(Trace(), "cleanup:") == 0 && Count(Trace(), "unload") == 0,
          "detector destruction retains runtime while token lives");
  survivor.reset();
  CheckLifetime(1);
}

void TestIndependentSlots() {
  ClearTrace();
  const auto pixels = PatternImage();
  const auto small = SmallImage();
  {
    NpuArmorDetector first("detector-u8", MOCK_CVIRUNTIME_PATH);
    NpuArmorDetector second("detector-bf16", MOCK_CVIRUNTIME_PATH);
    CheckFrame(first.detect({pixels.data(), 640, 480}, pixels.size(), {}), false, false);

    auto first_start = first.beginInfer({small.data(), 320, 160}, small.size(), {});
    auto second_start =
        second.beginInfer({pixels.data(), 640, 480}, pixels.size(), {});
    Require(first_start.token && second_start.token, "two independent slots acquired");

    InferenceToken first_token(std::move(*first_start.token));
    first_start.token.reset();
    NpuArmorFrameResult first_result;
    std::exception_ptr worker_error;
    std::thread finisher([&first, &first_result, &worker_error,
                          token = std::move(first_token)]() mutable {
      try {
        first_result = first.finishInfer(std::move(token));
      } catch (...) {
        worker_error = std::current_exception();
      }
    });

    NpuArmorFrameResult second_result;
    std::exception_ptr main_error;
    try {
      second_result = second.finishInfer(std::move(*second_start.token));
    } catch (...) {
      main_error = std::current_exception();
    }
    finisher.join();
    if (main_error) {
      std::rethrow_exception(main_error);
    }
    if (worker_error) {
      std::rethrow_exception(worker_error);
    }
    CheckFrame(second_result, false, false);
    CheckFrame(first_result, true, false);
  }
  CheckLifetime(3, 2, 2, 1);
}

void TestDynamicRoiDetector() {
  ClearTrace();
  const auto pixels = PatternImage();
  {
    NpuArmorDetector roi_det("roi256-bf16", MOCK_CVIRUNTIME_PATH);
    Require(roi_det.inputWidth() == 256 && roi_det.inputHeight() == 256 &&
                roi_det.candidateCount() == 1344,
            "roi256 detector exposes dynamic input/candidate geometry");

    // 传入 6300 候选数与 256x256 模型不匹配时须拒绝。
    ArmorDecodeOptions bad_opts;
    bad_opts.candidates = 6300;
    CheckRejected(roi_det.detect({pixels.data(), 640, 480}, pixels.size(), bad_opts));

    // 越界 ROI 须在触碰张量前被拒绝。
    ArmorDecodeOptions roi_opts;
    roi_opts.candidates = roi_det.candidateCount();
    roi_opts.my_color = ArmorSelfColor::kBoth;
    ArmorImage bad_roi{pixels.data(), 640, 480, ArmorPixelLayout::kRgbPacked, {500, 0, 256, 256}};
    CheckRejected(roi_det.detect(bad_roi, pixels.size(), roi_opts));

    // 合法 ROI (150, 90, 256, 256)：网络内 (98,108)-(158,148) 须自动还原到整图 (248,198)-(308,238)。
    ArmorImage roi_img{pixels.data(), 640, 480, ArmorPixelLayout::kRgbPlanar, {150, 90, 256, 256}};
    const auto result = roi_det.detect(roi_img, pixels.size(), roi_opts);
    Require(result.decoded.ok && result.decoded.detections.size() == 1u,
            "roi256 detect succeeds");
    const auto &det = result.decoded.detections.front();
    Require(det.class_id == 1 && det.color_id == 0, "roi256 class and color");
    Require(det.points[0].x == 248.0f && det.points[0].y == 198.0f &&
                det.points[2].x == 308.0f && det.points[2].y == 238.0f,
            "roi256 coordinates restored to full-frame space");
  }
  CheckLifetime(1);
}
}  // namespace

int main(int argc, char **argv) {
  try {
    Require(argc == 2, "expected absolute trace path");
    trace_path = argv[1];
    Require(setenv("NPU_RUNTIME_MOCK_TRACE", trace_path.c_str(), 1) == 0, "set trace env");
    TestDtype("detector-u8");
    TestDtype("detector-bf16");
    TestDtype("detector-fp32");
    TestInvalidRequests();
    TestForwardFailure();
    TestOutputPointerFailure();
    TestTensorFile();
    TestTwoStageEquivalent();
    TestBusyPreservesOutput();
    TestWrongOwnerDoesNotMoveToken();
    TestTokenAbandonAndRepeat();
    TestTokenOutlivesDetector();
    TestIndependentSlots();
    TestDynamicRoiDetector();
    std::cout << "npu armor detector: OK (dtypes, staged tokens, isolation, tensor-file)\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "npu armor detector: " << error.what() << '\n';
    return 1;
  }
}
