/**
 * @file armor_detector.hpp
 * @brief 逐帧常驻的装甲板检测接口：一个已注册模型每帧完成 letterbox 预处理、前向与 v8-21 解码。
 * @note 公共头只包含 armor_decode.hpp 与标准库，不含板端 SDK 头、Eigen 或 OpenCV。
 *       一个实例绑定一个 cvimodel，构造时注册一次并复用，多帧不重新注册。
 *       beginInfer 在 forward 线程内完成输入验证、预处理、forward 和输出指针捕获；
 *       finishInfer 只执行 CPU 解码。同一实例最多存在一个未消费 token，token 释放前禁止再次
 *       infer 或 detect。
 */
#pragma once

#include "nano_armor_vision/armor_decode.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace nano_armor_vision {

struct NpuArmorInferenceStart;

/** @brief 单帧检测结果。 */
struct NpuArmorFrameResult {
  ArmorDecodeResult decoded;  ///< 解码结果；ok=false 时 error 说明原因，detections 为空
  /// 阶段耗时，单位 ms，顺序为 preprocess、forward、output_copy、decode；未执行的阶段为 -1；
  /// output_copy 为 0 表示当前实现没有显式输出复制。
  std::array<double, 4> stage_ms{-1, -1, -1, -1};
};

/** @brief 常驻 NPU 装甲板检测器；不可拷贝、不可移动。 */
class NpuArmorDetector {
 private:
  struct Impl;

 public:
  /**
   * @brief beginInfer 成功后的单次输出 lease；内部保存只读输出指针、变换和 decode 参数。
   * @note 只能移动，不能复制或 move-assign。析构未消费 token 等同放弃本次结果并释放 lease。
   *       token 可晚于 detector 析构，共享控制状态会保持运行时资源到 token 释放。
   */
  class InferenceToken {
   public:
    ~InferenceToken();
    InferenceToken(InferenceToken&&) noexcept;
    InferenceToken& operator=(InferenceToken&&) = delete;
    InferenceToken(const InferenceToken&) = delete;
    InferenceToken& operator=(const InferenceToken&) = delete;
    explicit operator bool() const noexcept;

   private:
    friend class NpuArmorDetector;
    InferenceToken(std::shared_ptr<Impl> impl, std::uint64_t lease_id,
                   ArmorLetterbox box, ArmorDecodeOptions options,
                   const float* output, std::array<double, 2> stage_ms);

    std::shared_ptr<Impl> impl_;
    std::uint64_t lease_id_{0};
    ArmorLetterbox box_{};
    ArmorDecodeOptions options_{};
    const float* output_{nullptr};
    std::array<double, 2> stage_ms_{-1, -1};
  };

  /**
   * @brief 加载运行库并注册模型。
   * @param model_path cvimodel 路径。
   * @param library_path 运行库路径，默认 libcviruntime.so。
   * @throw std::runtime_error 运行库打开、符号解析、模型注册、张量获取或张量契约校验失败。
   */
  explicit NpuArmorDetector(const std::string& model_path,
                            const std::string& library_path = "libcviruntime.so");
  ~NpuArmorDetector();

  NpuArmorDetector(const NpuArmorDetector&) = delete;
  NpuArmorDetector& operator=(const NpuArmorDetector&) = delete;
  NpuArmorDetector(NpuArmorDetector&&) = delete;
  NpuArmorDetector& operator=(NpuArmorDetector&&) = delete;

  /** @brief 当前已加载模型的输入宽度 px。 */
  int inputWidth() const noexcept;
  /** @brief 当前已加载模型的输入高度 px。 */
  int inputHeight() const noexcept;
  /** @brief 当前已加载模型输出的候选总数（如 640x480 为 6300，256x256 为 1344）。 */
  int candidateCount() const noexcept;

  /**
   * @brief 同步完成输入验证、预处理、forward，并捕获当前输出指针。
   * @param image 行主序 RGB8 图像视图，须非空且宽高为正。
   * @param rgb_bytes image.rgb 的字节数，须等于 width * height * 3。
   * @param options 解码参数。
   * @param before_forward 输入张量写完后、SDK forward 前的同步回调。
   * @param after_preprocess_verify 预处理写完输入张量后、forward 前的可选一致性校验；
   *        返回 false 时中止本次前向并释放 lease（用于共享内存 Seqlock 撕裂检测）。
   */
  NpuArmorInferenceStart beginInfer(const ArmorImage& image, std::size_t rgb_bytes,
                                    const ArmorDecodeOptions& options,
                                    const std::function<void()>& before_forward = {},
                                    const std::function<bool()>& after_preprocess_verify = {});

  /** @brief 消费 token，仅执行 CPU decode。 */
  NpuArmorFrameResult finishInfer(InferenceToken&& token);

  /** @brief 同步处理一帧 RGB8 图像。 */
  NpuArmorFrameResult detect(const ArmorImage& image, std::size_t rgb_bytes,
                             const ArmorDecodeOptions& options,
                             const std::function<bool()>& after_preprocess_verify = {});

 private:
  std::shared_ptr<Impl> impl_;
};

/** @brief beginInfer 结果；只有 token 非空时 forward 和输出指针捕获已完成。 */
struct NpuArmorInferenceStart {
  ArmorDecodeResult validation;
  std::array<double, 4> stage_ms{-1, -1, -1, -1};
  std::optional<NpuArmorDetector::InferenceToken> token;
};

}  // namespace nano_armor_vision
