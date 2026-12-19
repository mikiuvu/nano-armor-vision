/**
 * @file armor_detector.cpp
 * @brief armor_detector.hpp 的实现：逐帧预处理、前向与输出解码。
 */
#include "nano_armor_vision/armor_detector.hpp"
#include "nano_armor_vision/npu_runtime.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace nano_armor_vision {
namespace {
using Clock = std::chrono::steady_clock;

// 各阶段耗时统一以 steady_clock 计，单位毫秒。
double ElapsedMs(Clock::time_point begin) {
  return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}

// 解码阈值语义：有限且落在 [0,1]。
bool ValidThreshold(float value) {
  return std::isfinite(value) && value >= 0.0f && value <= 1.0f;
}
}  // namespace

struct NpuArmorDetector::Impl {
  // 运行时输入张量的元素类型，构造时按模型元数据判定一次。
  enum class InputType { kU8, kBf16, kFp32 };

  Impl(const std::string &model_path, const std::string &library_path)
      : runtime(model_path, library_path) {
    const std::string format = runtimeFormatName(runtime.input().format);
    if (format == "uint8") {
      input_type = InputType::kU8;
    } else if (format == "bf16") {
      input_type = InputType::kBf16;
    } else if (format == "fp32") {
      input_type = InputType::kFp32;
    } else {
      // RuntimeModel 已把输入 dtype 限定为 fp32/bf16/uint8，这里只做兜底拒绝。
      throw std::runtime_error("unsupported armor input format: " + format);
    }
    input_height = static_cast<int>(runtime.input().shape[2]);
    input_width = static_cast<int>(runtime.input().shape[3]);
    candidate_count = static_cast<int>(runtime.output().shape[2]);
  }

  // lease 为 0 表示实例空闲；pending 检查先于任何 runtime 张量访问。
  std::uint64_t AcquireLease() {
    std::uint64_t lease_id = next_lease_id.fetch_add(1, std::memory_order_relaxed);
    if (lease_id == 0)
      lease_id = next_lease_id.fetch_add(1, std::memory_order_relaxed);
    std::uint64_t expected = 0;
    if (!lease_id_in_use.compare_exchange_strong(expected, lease_id,
                                                 std::memory_order_acq_rel,
                                                 std::memory_order_acquire)) {
      throw std::logic_error(
          "NpuArmorDetector already has an unfinished inference token");
    }
    return lease_id;
  }

  void ReleaseLease(std::uint64_t lease_id) noexcept {
    std::uint64_t expected = lease_id;
    lease_id_in_use.compare_exchange_strong(expected, 0, std::memory_order_acq_rel,
                                            std::memory_order_acquire);
  }

  bool HoldsLease(std::uint64_t lease_id) const noexcept {
    return lease_id != 0 &&
           lease_id_in_use.load(std::memory_order_acquire) == lease_id;
  }

  RuntimeModel runtime;  // 已注册模型，多帧复用
  InputType input_type{InputType::kU8};
  int input_width{kArmorInputWidth};
  int input_height{kArmorInputHeight};
  int candidate_count{kArmorCandidateCount};
  std::atomic<std::uint64_t> lease_id_in_use{0};
  std::atomic<std::uint64_t> next_lease_id{1};
};

NpuArmorDetector::NpuArmorDetector(const std::string &model_path,
                                   const std::string &library_path)
    : impl_(std::make_shared<Impl>(model_path, library_path)) {}

NpuArmorDetector::~NpuArmorDetector() = default;

int NpuArmorDetector::inputWidth() const noexcept { return impl_->input_width; }

int NpuArmorDetector::inputHeight() const noexcept { return impl_->input_height; }

int NpuArmorDetector::candidateCount() const noexcept { return impl_->candidate_count; }

NpuArmorDetector::InferenceToken::InferenceToken(std::shared_ptr<Impl> impl,
                                                 std::uint64_t lease_id,
                                                 ArmorLetterbox box,
                                                 ArmorDecodeOptions options,
                                                 const float *output,
                                                 std::array<double, 2> stage_ms)
    : impl_(std::move(impl)),
      lease_id_(lease_id),
      box_(box),
      options_(options),
      output_(output),
      stage_ms_(stage_ms) {}

NpuArmorDetector::InferenceToken::~InferenceToken() {
  if (impl_ && lease_id_ != 0) {
    impl_->ReleaseLease(lease_id_);
  }
}

NpuArmorDetector::InferenceToken::InferenceToken(InferenceToken &&other) noexcept
    : impl_(std::move(other.impl_)),
      lease_id_(other.lease_id_),
      box_(other.box_),
      options_(other.options_),
      output_(other.output_),
      stage_ms_(other.stage_ms_) {
  other.lease_id_ = 0;
  other.output_ = nullptr;
}

NpuArmorDetector::InferenceToken::operator bool() const noexcept {
  return impl_ && lease_id_ != 0 && output_ != nullptr;
}

NpuArmorInferenceStart NpuArmorDetector::beginInfer(
    const ArmorImage &image, std::size_t rgb_bytes,
    const ArmorDecodeOptions &options,
    const std::function<void()> &before_forward,
    const std::function<bool()> &after_preprocess_verify) {
  // pending 检查必须先于任何运行时张量或元数据访问。
  const std::uint64_t lease_id = impl_->AcquireLease();
  struct LeaseGuard {
    Impl *impl;
    std::uint64_t lease_id;
    bool transferred{false};

    ~LeaseGuard() {
      if (!transferred) {
        impl->ReleaseLease(lease_id);
      }
    }
  } lease{impl_.get(), lease_id};

  NpuArmorInferenceStart start;
  auto reject = [&start](std::string error) {
    start.validation.error = std::move(error);
    return std::move(start);
  };

  if (image.rgb == nullptr || image.width <= 0 || image.height <= 0) {
    return reject("RGB8 image requires a non-null buffer and positive dimensions");
  }
  // 先按尺寸做溢出检查，再算期望字节数，避免 width * height * 3 回绕。
  const std::size_t width = static_cast<std::size_t>(image.width);
  const std::size_t height = static_cast<std::size_t>(image.height);
  const std::size_t limit = std::numeric_limits<std::size_t>::max();
  if (width > limit / height || width * height > limit / 3) {
    return reject("image dimensions overflow the byte count");
  }
  const std::size_t expected_bytes = width * height * 3;
  if (rgb_bytes != expected_bytes) {
    return reject("rgb_bytes " + std::to_string(rgb_bytes) + " != " +
                  std::to_string(expected_bytes));
  }
  if (options.features != kArmorFeatureCount || options.candidates != impl_->candidate_count) {
    return reject("armor output requires features=21 and candidates=" +
                  std::to_string(impl_->candidate_count));
  }
  const std::size_t output_count = impl_->runtime.output().count;
  if (options.tensor_length != 0 && options.tensor_length != output_count) {
    return reject("tensor_length " + std::to_string(options.tensor_length) +
                  " != output element count " + std::to_string(output_count));
  }
  if (!ValidThreshold(options.score_threshold) || !ValidThreshold(options.nms_threshold)) {
    return reject("score and nms thresholds must be finite and within [0, 1]");
  }
  if (options.my_color != ArmorSelfColor::kRed && options.my_color != ArmorSelfColor::kBlue &&
      options.my_color != ArmorSelfColor::kBoth) {
    return reject("unknown armor self color");
  }
  const ArmorLetterbox box = armorLetterbox(image, impl_->input_width, impl_->input_height);
  if (!box.valid) {
    return reject("invalid letterbox transform");
  }

  // 参数全部合法后才触碰张量：指针为空会在此抛出，此时四个阶段都未开始。
  void *const input = impl_->runtime.inputData();
  const std::size_t input_count = impl_->runtime.input().count;

  const auto preprocess_begin = Clock::now();
  bool written = false;
  switch (impl_->input_type) {
    case Impl::InputType::kU8:
      written = writeArmorInputRgbU8To(image, box, static_cast<uint8_t *>(input), input_count);
      break;
    case Impl::InputType::kBf16:
      written = writeArmorInputRgbBf16To(image, box, static_cast<uint16_t *>(input), input_count);
      break;
    case Impl::InputType::kFp32:
      written = writeArmorInputRgbFloatTo(image, box, static_cast<float *>(input), input_count);
      break;
  }
  const double preprocess_ms = ElapsedMs(preprocess_begin);
  if (!written) {
    throw std::runtime_error("armor input direct write failed");
  }
  if (after_preprocess_verify && !after_preprocess_verify()) {
    start.stage_ms[0] = preprocess_ms;
    return reject("camera_frame_torn");
  }

  if (before_forward) before_forward();
  const auto forward_begin = Clock::now();
  impl_->runtime.forward();
  const double forward_ms = ElapsedMs(forward_begin);

  // 输出指针在 forward 线程内捕获；lease 保证下一次 forward 不会覆盖它。
  const float *const output = static_cast<const float *>(impl_->runtime.outputData());
  ArmorDecodeOptions decode_options = options;
  decode_options.tensor_length = output_count;
  InferenceToken token(impl_, lease_id, box, decode_options, output,
                       std::array<double, 2>{preprocess_ms, forward_ms});
  start.token.emplace(std::move(token));
  start.validation.ok = true;
  start.stage_ms[0] = preprocess_ms;
  start.stage_ms[1] = forward_ms;
  lease.transferred = true;
  return start;
}

NpuArmorFrameResult NpuArmorDetector::finishInfer(InferenceToken &&token) {
  if (!token) {
    throw std::logic_error("finishInfer requires a non-empty inference token");
  }
  if (token.impl_ != impl_) {
    throw std::logic_error("inference token belongs to another detector");
  }
  if (!impl_->HoldsLease(token.lease_id_)) {
    throw std::logic_error("inference token has already been consumed");
  }

  // 所有权校验完成后才移动；之后的 return 或异常均由局部 token 释放 lease。
  InferenceToken active(std::move(token));
  NpuArmorFrameResult result;
  result.stage_ms[0] = active.stage_ms_[0];
  result.stage_ms[1] = active.stage_ms_[1];
  result.stage_ms[2] = 0.0;
  const auto decode_begin = Clock::now();
  result.decoded = decodeArmorV8(active.output_, active.options_, active.box_);
  result.stage_ms[3] = ElapsedMs(decode_begin);
  return result;
}

NpuArmorFrameResult NpuArmorDetector::detect(const ArmorImage &image,
                                             std::size_t rgb_bytes,
                                             const ArmorDecodeOptions &options,
                                             const std::function<bool()> &after_preprocess_verify) {
  NpuArmorInferenceStart start =
      beginInfer(image, rgb_bytes, options, {}, after_preprocess_verify);
  if (!start.token) {
    NpuArmorFrameResult result;
    result.decoded = std::move(start.validation);
    result.stage_ms = start.stage_ms;
    return result;
  }
  NpuArmorFrameResult result = finishInfer(std::move(*start.token));
  return result;
}

}  // namespace nano_armor_vision
