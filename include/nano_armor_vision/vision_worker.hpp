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
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace nano_armor_vision {

/** @brief 双模型锁定态动态 ROI 跟踪配置；默认关闭，保持纯全图推理行为。 */
struct RoiTrackerConfig {
  bool enabled{false};                 ///< 是否启用锁定态小分辨率 ROI 模型
  std::string model_path;              ///< 锁定态 ROI .cvimodel 路径（enabled=true 时必填）
  float expand_scale{2.4f};            ///< 相对目标外接框的 ROI 扩展倍率，须落在 [1, 8]
  int min_size_px{0};                  ///< 最小 ROI 边长 px（0 表示自动匹配 ROI 模型输入边长）
  int max_size_px{0};                  ///< 最大 ROI 边长 px（0 表示仅按原图画幅限制）
  int max_misses{1};                   ///< 锁定态允许连续未命中帧数，超过后立即退回全图搜索
  int full_refresh_frames{15};         ///< 锁定态每连续处理 N 帧强制回全图模型复核（0 关闭）
  double max_reproj_error_px{6.0};     ///< 锁定态 PnP 重投影误差门限 px（<=0 不启用门限）
  double velocity_gain{0.5};           ///< 相邻锁定帧中心速度外推增益，须落在 [0, 2]
  double max_predict_shift_px{80.0};   ///< 单帧速度外推最大位移 px
};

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
  RoiTrackerConfig roi_tracker{};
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

/** @brief 直接读取底层共享缓冲的只读帧描述符，省去中间整帧拷贝。 */
struct ArmorDirectFrame {
  ArmorImage image{};                         ///< 底层像素视图（支持交错或连续三平面）
  std::size_t rgb_bytes{0};                   ///< 像素区字节数，须等于 width * height * 3
  std::shared_ptr<const void> owner;          ///< 保活底层映射直到本次预处理完成
  std::function<bool()> validate_before_read; ///< 读像素前可选检查（如共享槽仍未改写）
  std::function<bool()> validate_after_read;  ///< 写完 NPU 输入后可选检查（检测读中撕裂）
};

/** @brief 单帧处理请求；必须提供严格递增的非零曝光时戳 stamp。 */
struct VisionRequest {
  uint64_t stamp{0};
  uint64_t sequence{0};
  std::shared_ptr<const PpmImage> image;
  std::string image_path;
  std::optional<ArmorDirectFrame> direct_frame;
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
  bool used_roi_model{false};
  ArmorRoiRect roi_rect{};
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
  uint64_t full_frames{0};
  uint64_t roi_frames{0};
  uint64_t roi_fallbacks{0};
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
  /** @brief 当前是否存在立即可启动推理的空闲槽且无排队中的待处理帧。 */
  bool readyForSubmit() const;
  /** @brief 当前正在排队或执行中的在途请求数（不含已发布到结果信箱的帧）。 */
  int inflightCount() const;
  /**
   * @brief 等待直至有新完成结果可供 poll、工作器停止、外部调用 wakeWaiters 或超时。
   * @param timeout_us 最长阻塞时长，单位 us。
   * @return 返回 true 表示当前已有已完成结果待取。
   */
  bool waitForCompleted(uint64_t timeout_us);
  /** @brief 立即唤醒 waitForCompleted 中的等待线程。 */
  void wakeWaiters();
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
