/**
 * @file vision_worker.hpp
 * @brief NPU 装甲检测异步工作器：支持单槽与双槽流水线、最新待处理帧替换及可选延后解码调度。
 * @note 启用 NANO_ARMOR_VISION_HAS_PNP 时支持在同一工作线程内执行候选筛选与四角 PnP；
 *       纯 core+worker 构建不依赖 OpenCV 或 Eigen。
 */
#pragma once

#include "nano_armor_vision/armor_decode.hpp"
#include "nano_armor_vision/armor_detector.hpp"
#include "nano_armor_vision/ppm.hpp"
#ifdef NANO_ARMOR_VISION_HAS_PNP
#include "nano_armor_vision/armor_pnp.hpp"
#endif

#include <array>
#include <cstdint>
#ifdef NANO_ARMOR_VISION_DEFER_TEST_HOOKS
#include <functional>
#endif
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace nano_armor_vision {

/** @brief NPU 视觉工作器配置。 */
struct VisionConfig {
  std::string model_path;
  std::string library_path{"libcviruntime.so"};
  ArmorDecodeOptions decode{
      kArmorFeatureCount, kArmorCandidateCount,
      kArmorDefaultScoreThreshold, kArmorDefaultNmsThreshold,
      kArmorSelfColorUnspecified, 0};
  int width{0};
  int height{0};
  int pipeline_slots{1};
  bool defer_decode_until_next_forward{false};
#ifdef NANO_ARMOR_VISION_HAS_PNP
  bool enable_pnp{false};
  ArmorCalibrationConfig calibration{};
#endif
#ifdef NANO_ARMOR_VISION_DEFER_TEST_HOOKS
  int test_decode_delay_ms{0};
  int test_throw_decode_sequence{-1};
  int test_defer_arm_delay_ms{0};
  bool test_throw_after_defer_arm{false};
  std::uint64_t test_pause_decode_wait_sequence{0};
  std::function<void()> test_after_defer_arm;
  std::function<void()> test_before_decode_wait;
  std::function<void()> test_before_defer_release;
  std::function<void()> test_after_unlocked_defer_release;
  bool test_unlocked_defer_release{false};
#endif
};

/** @brief 校验 VisionConfig；缺少必要字段或取值越界时抛出 std::invalid_argument。 */
void validateVisionConfig(const VisionConfig& config);

/** @brief 单帧处理请求；必须提供严格递增的非零曝光时戳 stamp。 */
struct VisionRequest {
  uint64_t stamp{0};
  uint64_t sequence{0};
  std::shared_ptr<const PpmImage> image;
  std::string image_path;
  bool verify_metadata{true};
#ifdef NANO_ARMOR_VISION_HAS_PNP
  bool verify_camera{false};
  CameraIntrinsics camera{};
#endif
};

/** @brief 单帧检测与可选 PnP 输出结果；未执行阶段耗时字段保持 -1。 */
struct VisionResult {
  uint64_t stamp{0};
  uint64_t sequence{0};
  bool frame_valid{false};
  std::vector<ArmorDetection> detections;
  std::array<double, 4> stage_ms{-1.0, -1.0, -1.0, -1.0};
  double compute_ms{-1.0};
#ifdef NANO_ARMOR_VISION_HAS_PNP
  bool pnp_attempted{false};
  double pnp_ms{-1.0};
  ArmorPose pose{};
#endif
  std::string error;
};

/** @brief 工作器统计快照。 */
struct VisionWorkerStats {
  uint64_t submitted{0};
  uint64_t completed{0};
  uint64_t pending_replaced{0};
  uint64_t result_replaced{0};
  uint64_t submit_invalid{0};
  uint64_t submit_busy{0};
  uint64_t submit_stopped{0};
  uint64_t poll_busy{0};
  uint64_t stale{0};
  uint64_t future{0};
  uint64_t failed{0};
  uint64_t fatal{0};
  uint64_t max_inflight{0};
  uint64_t max_ready{0};
  uint64_t forward_decode_overlap_samples{0};
  std::string fatal_error;
  int worker_nice{-1};
  double last_compute_ms{0.0};
  double max_compute_ms{0.0};
};

/**
 * @brief NPU 视觉后台工作器：构造时在调用线程加载一个或两个模型，析构时等待在途任务并释放。
 * @note submit/poll/stats 应由同一控制线程调用；submit/poll 仅尝试消息锁，不阻塞推理。
 */
class VisionWorker {
 public:
  explicit VisionWorker(const VisionConfig& config);
  ~VisionWorker();

  VisionWorker(const VisionWorker&) = delete;
  VisionWorker& operator=(const VisionWorker&) = delete;
  VisionWorker(VisionWorker&&) = delete;
  VisionWorker& operator=(VisionWorker&&) = delete;

  bool submit(VisionRequest request);
  std::optional<VisionResult> poll(uint64_t now, uint64_t timeout);
  VisionWorkerStats stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  uint64_t last_submitted_{0};
  uint64_t last_published_{0};
  uint64_t submit_invalid_{0};
  uint64_t submit_busy_{0};
  uint64_t submit_stopped_{0};
  uint64_t poll_busy_{0};
};

}  // namespace nano_armor_vision
