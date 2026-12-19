/**
 * @file vision_worker.cpp
 * @brief vision_worker.hpp 的实现：NPU 单槽/双槽工作线程、defer-decode 与结果信箱。
 */
#include "nano_armor_vision/vision_worker.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#ifdef __linux__
#include <sys/resource.h>
#endif

namespace nano_armor_vision {
namespace {

using Clock = std::chrono::steady_clock;

double elapsedMs(Clock::time_point begin) {
  return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}

bool validThreshold(float value) {
  return std::isfinite(value) && value >= 0.0f && value <= 1.0f;
}

VisionConfig validatedConfig(VisionConfig config) {
  validateVisionConfig(config);
  return config;
}

struct Completed {
  VisionResult result;
  double compute_ms{0.0};
  bool ran_full{false};
  bool ran_roi{false};
  bool triggered_roi_fallback{false};
};

struct RoiTrackState {
  bool locked{false};
  bool force_full_next{false};
  int consecutive_misses{0};
  int roi_frames_since_refresh{0};
  double last_cx{0.0};
  double last_cy{0.0};
  double last_box_w{0.0};
  double last_box_h{0.0};
  uint64_t last_stamp_us{0};
  bool has_velocity{false};
  double vx_px_s{0.0};
  double vy_px_s{0.0};

  void reset() {
    locked = false;
    force_full_next = false;
    consecutive_misses = 0;
    roi_frames_since_refresh = 0;
    has_velocity = false;
    vx_px_s = 0.0;
    vy_px_s = 0.0;
    last_stamp_us = 0;
  }
};

struct TrackAnchor {
  bool valid{false};
  bool reproj_gate_failed{false};
  double min_x{0.0};
  double min_y{0.0};
  double max_x{0.0};
  double max_y{0.0};
};

struct NpuContext {
  VisionConfig config;
  NpuArmorDetector detector;
  std::unique_ptr<NpuArmorDetector> roi_detector;
  ArmorDecodeOptions full_decode_options{};
  ArmorDecodeOptions roi_decode_options{};
  RoiTrackState roi_state{};
  explicit NpuContext(VisionConfig value)
      : config(std::move(value)), detector(config.model_path, config.library_path) {
    full_decode_options = config.decode;
    full_decode_options.candidates = detector.candidateCount();
    if (config.roi_tracker.enabled) {
      roi_detector = std::make_unique<NpuArmorDetector>(
          config.roi_tracker.model_path, config.library_path);
      roi_decode_options = config.decode;
      roi_decode_options.candidates = roi_detector->candidateCount();
      roi_decode_options.tensor_length = 0;
    }
  }
};

ArmorRoiRect computeNextRoiRect(const RoiTrackState& st, const VisionConfig& cfg,
                                const NpuArmorDetector& roi_det, uint64_t stamp_us) {
  double pred_cx = st.last_cx;
  double pred_cy = st.last_cy;
  if (st.has_velocity && stamp_us > st.last_stamp_us) {
    const double dt_s = static_cast<double>(stamp_us - st.last_stamp_us) * 1e-6;
    if (dt_s > 0.0 && dt_s <= 0.25) {
      const double max_shift = cfg.roi_tracker.max_predict_shift_px;
      const double dx = std::clamp(st.vx_px_s * dt_s * cfg.roi_tracker.velocity_gain,
                                   -max_shift, max_shift);
      const double dy = std::clamp(st.vy_px_s * dt_s * cfg.roi_tracker.velocity_gain,
                                   -max_shift, max_shift);
      pred_cx += dx;
      pred_cy += dy;
    }
  }

  const int model_w = roi_det.inputWidth();
  const int model_h = roi_det.inputHeight();
  const double miss_boost = 1.0 + 0.35 * static_cast<double>(st.consecutive_misses);
  const double expand = static_cast<double>(cfg.roi_tracker.expand_scale) * miss_boost;
  const int min_w = cfg.roi_tracker.min_size_px > 0 ? cfg.roi_tracker.min_size_px : model_w;
  const int min_h = cfg.roi_tracker.min_size_px > 0 ? cfg.roi_tracker.min_size_px : model_h;
  const double scale_w = (st.last_box_w * expand) / static_cast<double>(model_w);
  const double scale_h = (st.last_box_h * expand) / static_cast<double>(model_h);
  const double req_scale = std::max(1.0, std::max(scale_w, scale_h));

  int rw = std::max(min_w, static_cast<int>(std::ceil(static_cast<double>(model_w) * req_scale)));
  int rh = std::max(min_h, static_cast<int>(std::ceil(static_cast<double>(model_h) * req_scale)));
  if (cfg.roi_tracker.max_size_px > 0) {
    rw = std::min(rw, cfg.roi_tracker.max_size_px);
    rh = std::min(rh, cfg.roi_tracker.max_size_px);
  }
  rw = std::clamp(rw, 1, cfg.width);
  rh = std::clamp(rh, 1, cfg.height);

  int rx = static_cast<int>(std::lround(pred_cx - 0.5 * static_cast<double>(rw)));
  int ry = static_cast<int>(std::lround(pred_cy - 0.5 * static_cast<double>(rh)));
  rx = std::clamp(rx, 0, cfg.width - rw);
  ry = std::clamp(ry, 0, cfg.height - rh);
  return ArmorRoiRect{rx, ry, rw, rh};
}

TrackAnchor extractTrackAnchor(const VisionResult& result, const VisionConfig& config) {
  TrackAnchor anchor;
#ifdef NANO_ARMOR_VISION_HAS_PNP
  if (config.enable_pnp) {
    if (!result.pose.pnp_valid) {
      // 有检测到候选但四角几何未能通过 PnP 校验（如裁剪边缘截断或畸变），须立刻退回全图复核。
      if (!result.detections.empty()) {
        anchor.reproj_gate_failed = true;
      }
      return anchor;
    }
    if (config.roi_tracker.max_reproj_error_px > 0.0 &&
        (!std::isfinite(result.pose.pnp.reprojection_error_px) ||
         result.pose.pnp.reprojection_error_px > config.roi_tracker.max_reproj_error_px)) {
      anchor.reproj_gate_failed = true;
      return anchor;
    }
    double min_x = std::numeric_limits<double>::infinity();
    double min_y = std::numeric_limits<double>::infinity();
    double max_x = -std::numeric_limits<double>::infinity();
    double max_y = -std::numeric_limits<double>::infinity();
    for (const auto& pt : result.pose.pnp.corners) {
      if (!std::isfinite(pt.x()) || !std::isfinite(pt.y())) return anchor;
      min_x = std::min(min_x, pt.x());
      min_y = std::min(min_y, pt.y());
      max_x = std::max(max_x, pt.x());
      max_y = std::max(max_y, pt.y());
    }
    if (max_x <= min_x || max_y <= min_y) return anchor;
    anchor.valid = true;
    anchor.min_x = min_x;
    anchor.min_y = min_y;
    anchor.max_x = max_x;
    anchor.max_y = max_y;
    return anchor;
  }
#else
  (void)config;
#endif
  if (result.detections.empty()) return anchor;
  const auto best = std::max_element(
      result.detections.begin(), result.detections.end(),
      [](const ArmorDetection& a, const ArmorDetection& b) { return a.score < b.score; });
  double min_x = std::numeric_limits<double>::infinity();
  double min_y = std::numeric_limits<double>::infinity();
  double max_x = -std::numeric_limits<double>::infinity();
  double max_y = -std::numeric_limits<double>::infinity();
  for (const auto& pt : best->points) {
    if (!std::isfinite(pt.x) || !std::isfinite(pt.y)) return anchor;
    min_x = std::min(min_x, static_cast<double>(pt.x));
    min_y = std::min(min_y, static_cast<double>(pt.y));
    max_x = std::max(max_x, static_cast<double>(pt.x));
    max_y = std::max(max_y, static_cast<double>(pt.y));
  }
  if (max_x <= min_x || max_y <= min_y) return anchor;
  anchor.valid = true;
  anchor.min_x = min_x;
  anchor.min_y = min_y;
  anchor.max_x = max_x;
  anchor.max_y = max_y;
  return anchor;
}

void updateRoiTrackState(NpuContext& context, const VisionRequest& request, Completed& done) {
  if (!context.roi_detector) return;
  auto& st = context.roi_state;
  const auto& out = done.result;
  if (out.error == "camera_frame_torn") {
    // 共享内存读中撕裂为瞬态竞争，保持当前锁定状态与刷新计数不变。
    return;
  }
  if (!out.error.empty()) {
    st.reset();
    return;
  }

  const TrackAnchor anchor = extractTrackAnchor(out, context.config);
  if (anchor.valid) {
    const double cx = 0.5 * (anchor.min_x + anchor.max_x);
    const double cy = 0.5 * (anchor.min_y + anchor.max_y);
    const double bw = anchor.max_x - anchor.min_x;
    const double bh = anchor.max_y - anchor.min_y;
    if (st.locked && request.stamp > st.last_stamp_us) {
      const double dt_s = static_cast<double>(request.stamp - st.last_stamp_us) * 1e-6;
      if (dt_s > 1e-4 && dt_s <= 0.25) {
        const double inst_vx = (cx - st.last_cx) / dt_s;
        const double inst_vy = (cy - st.last_cy) / dt_s;
        if (st.has_velocity) {
          st.vx_px_s = 0.6 * inst_vx + 0.4 * st.vx_px_s;
          st.vy_px_s = 0.6 * inst_vy + 0.4 * st.vy_px_s;
        } else {
          st.vx_px_s = inst_vx;
          st.vy_px_s = inst_vy;
          st.has_velocity = true;
        }
      } else {
        st.has_velocity = false;
        st.vx_px_s = 0.0;
        st.vy_px_s = 0.0;
      }
    } else {
      st.has_velocity = false;
      st.vx_px_s = 0.0;
      st.vy_px_s = 0.0;
    }
    st.last_cx = cx;
    st.last_cy = cy;
    st.last_box_w = bw;
    st.last_box_h = bh;
    st.last_stamp_us = request.stamp;
    st.locked = true;
    st.consecutive_misses = 0;

    if (out.used_roi_model) {
      ++st.roi_frames_since_refresh;
      constexpr double kInteriorClipMarginPx = 2.0;
      const auto& roi = out.roi_rect;
      const bool clipped =
          (roi.x > 0 && anchor.min_x <= static_cast<double>(roi.x) + kInteriorClipMarginPx) ||
          (roi.x + roi.width < context.config.width &&
           anchor.max_x >= static_cast<double>(roi.x + roi.width) - kInteriorClipMarginPx) ||
          (roi.y > 0 && anchor.min_y <= static_cast<double>(roi.y) + kInteriorClipMarginPx) ||
          (roi.y + roi.height < context.config.height &&
           anchor.max_y >= static_cast<double>(roi.y + roi.height) - kInteriorClipMarginPx);
      const bool periodic_due =
          context.config.roi_tracker.full_refresh_frames > 0 &&
          st.roi_frames_since_refresh >= context.config.roi_tracker.full_refresh_frames;
      if (clipped || periodic_due) {
        st.force_full_next = true;
        done.triggered_roi_fallback = true;
      }
    } else {
      st.roi_frames_since_refresh = 0;
      st.force_full_next = false;
    }
    return;
  }

  if (out.used_roi_model) {
    ++st.consecutive_misses;
    if (anchor.reproj_gate_failed ||
        st.consecutive_misses > context.config.roi_tracker.max_misses) {
      st.reset();
      done.triggered_roi_fallback = true;
    }
  } else {
    st.reset();
  }
}

struct PreparedFrame {
  std::shared_ptr<const PpmImage> image;
  std::optional<ArmorDirectFrame> direct_frame;
  Completed done;
  bool can_infer{false};
};

PreparedFrame prepareFrame(const VisionRequest& request, const NpuContext& context) {
  PreparedFrame prepared;
  auto& out = prepared.done.result;
  out.stamp = request.stamp;
  out.sequence = request.sequence;
  if (!request.image && request.direct_frame.has_value()) {
    const auto& direct = *request.direct_frame;
    if (direct.image.rgb == nullptr || direct.image.width <= 0 || direct.image.height <= 0) {
      out.error = "camera_frame_mismatch";
      return prepared;
    }
    if (direct.validate_before_read && !direct.validate_before_read()) {
      out.error = "camera_frame_torn";
      return prepared;
    }
    out.frame_valid = true;
#ifdef NANO_ARMOR_VISION_HAS_PNP
    if (context.config.enable_pnp && request.verify_camera &&
        !cameraIntrinsicsMatchCalibration(request.camera, context.config.calibration)) {
      out.error = "camera_calibration_mismatch";
      return prepared;
    }
#endif
    if (direct.image.width != context.config.width ||
        direct.image.height != context.config.height) {
      out.error = "image_geometry_mismatch";
      return prepared;
    }
    prepared.direct_frame = request.direct_frame;
    prepared.can_infer = true;
    return prepared;
  }
  auto image = request.image;
  if (!image && !request.image_path.empty()) {
    auto loaded = readPpm(request.image_path);
    if (loaded) image = std::make_shared<const PpmImage>(std::move(*loaded));
  }
  if (!image || (request.verify_metadata &&
                 (image->timestamp_us != request.stamp || image->frame_seq != request.sequence))) {
    out.error = "camera_frame_mismatch";
    return prepared;
  }
  out.frame_valid = true;
#ifdef NANO_ARMOR_VISION_HAS_PNP
  if (context.config.enable_pnp && request.verify_camera &&
      !cameraIntrinsicsMatchCalibration(request.camera, context.config.calibration)) {
    out.error = "camera_calibration_mismatch";
    return prepared;
  }
#endif
  if (image->width != context.config.width || image->height != context.config.height) {
    out.error = "image_geometry_mismatch";
    return prepared;
  }
  prepared.image = std::move(image);
  prepared.can_infer = true;
  return prepared;
}

void applyFrameResult(const NpuContext& context, NpuArmorFrameResult&& frame, Completed& done) {
  auto& out = done.result;
  out.stage_ms = frame.stage_ms;
  if (!frame.decoded.ok) {
    out.detections.clear();
    out.error = frame.decoded.error;
    return;
  }
  out.detections = std::move(frame.decoded.detections);
#ifdef NANO_ARMOR_VISION_HAS_PNP
  if (context.config.enable_pnp) {
    out.pnp_attempted = true;
    const auto pnp_begin = Clock::now();
    out.pose = selectArmorPose(out.detections, context.config.calibration);
    out.pnp_ms = elapsedMs(pnp_begin);
  }
#else
  (void)context;
#endif
}

Completed processSingleFrame(const VisionRequest& request, NpuContext& context) {
  const auto start = Clock::now();
  Completed done;
  try {
    auto prepared = prepareFrame(request, context);
    done = std::move(prepared.done);
    if (prepared.can_infer) {
      const bool use_roi = context.roi_detector != nullptr && context.roi_state.locked &&
                           !context.roi_state.force_full_next;
      ArmorRoiRect roi_rect{};
      if (use_roi) {
        roi_rect = computeNextRoiRect(context.roi_state, context.config, *context.roi_detector,
                                      request.stamp);
        done.result.used_roi_model = true;
        done.result.roi_rect = roi_rect;
        done.ran_roi = true;
      } else {
        done.ran_full = true;
      }
      NpuArmorDetector& active_detector = use_roi ? *context.roi_detector : context.detector;
      const ArmorDecodeOptions& active_options =
          use_roi ? context.roi_decode_options : context.full_decode_options;
      if (prepared.direct_frame.has_value()) {
        const auto& direct = *prepared.direct_frame;
        ArmorImage view = direct.image;
        if (use_roi) view.roi = roi_rect;
        applyFrameResult(
            context,
            active_detector.detect(view, direct.rgb_bytes, active_options,
                                   direct.validate_after_read),
            done);
      } else {
        const ArmorPixelLayout layout = prepared.image->rgb_planar
                                            ? ArmorPixelLayout::kRgbPlanar
                                            : ArmorPixelLayout::kRgbPacked;
        const ArmorImage view{prepared.image->rgb.data(), prepared.image->width,
                              prepared.image->height, layout, roi_rect};
        applyFrameResult(
            context,
            active_detector.detect(view, prepared.image->rgb.size(), active_options),
            done);
      }
      updateRoiTrackState(context, request, done);
    }
  } catch (const std::exception& error) {
    context.roi_state.reset();
    done.result.stamp = request.stamp;
    done.result.sequence = request.sequence;
    done.result.error = error.what();
  } catch (...) {
    context.roi_state.reset();
    done.result.stamp = request.stamp;
    done.result.sequence = request.sequence;
    done.result.error = "npu processing failed";
  }
  done.compute_ms = elapsedMs(start);
  done.result.compute_ms = done.compute_ms;
  return done;
}

}  // namespace

void validateVisionConfig(const VisionConfig& config) {
  if (config.model_path.empty())
    throw std::invalid_argument("vision.model_path must be non-empty");
  if (config.library_path.empty())
    throw std::invalid_argument("vision.library_path must be non-empty");
  if (config.width <= 0 || config.height <= 0)
    throw std::invalid_argument("vision width/height must be positive");
  if (!validThreshold(config.decode.score_threshold) ||
      !validThreshold(config.decode.nms_threshold))
    throw std::invalid_argument("vision score/nms thresholds must be finite in [0,1]");
  if (config.decode.features != kArmorFeatureCount)
    throw std::invalid_argument("vision.decode.features must be 21");
  if (config.decode.candidates != kArmorCandidateCount)
    throw std::invalid_argument("vision.decode.candidates must be 6300");
  const auto tensor_elements = static_cast<std::size_t>(kArmorFeatureCount) *
                               static_cast<std::size_t>(kArmorCandidateCount);
  if (config.decode.tensor_length != 0 && config.decode.tensor_length != tensor_elements)
    throw std::invalid_argument("vision.decode.tensor_length must be 0 or features * candidates");
  const int color = static_cast<int>(config.decode.my_color);
  if (color != 0 && color != 1 && color != 2)
    throw std::invalid_argument(
        "vision.my_color must be given explicitly: 0 (own red), 1 (own blue) "
        "or 2 (keep both, for replay only)");
  if (config.pipeline_slots != 1 && config.pipeline_slots != 2)
    throw std::invalid_argument("vision.pipeline_slots must be 1 or 2");
  if (config.defer_decode_until_next_forward && config.pipeline_slots != 2)
    throw std::invalid_argument(
        "vision.defer_decode_until_next_forward requires pipeline_slots=2");
  const auto& roi = config.roi_tracker;
  if (!std::isfinite(roi.expand_scale) || roi.expand_scale < 1.0f || roi.expand_scale > 8.0f)
    throw std::invalid_argument("vision.roi_tracker.expand_scale must be finite in [1, 8]");
  if (roi.min_size_px < 0 || roi.max_size_px < 0)
    throw std::invalid_argument("vision.roi_tracker min/max size must be non-negative");
  if (roi.min_size_px > 0 && roi.max_size_px > 0 && roi.min_size_px > roi.max_size_px)
    throw std::invalid_argument("vision.roi_tracker.min_size_px must be <= max_size_px");
  if (roi.max_misses < 0)
    throw std::invalid_argument("vision.roi_tracker.max_misses must be non-negative");
  if (roi.full_refresh_frames < 0)
    throw std::invalid_argument("vision.roi_tracker.full_refresh_frames must be non-negative");
  if (!std::isfinite(roi.max_reproj_error_px) || roi.max_reproj_error_px < 0.0)
    throw std::invalid_argument("vision.roi_tracker.max_reproj_error_px must be finite and >= 0");
  if (!std::isfinite(roi.velocity_gain) || roi.velocity_gain < 0.0 || roi.velocity_gain > 2.0)
    throw std::invalid_argument("vision.roi_tracker.velocity_gain must be finite in [0, 2]");
  if (!std::isfinite(roi.max_predict_shift_px) || roi.max_predict_shift_px < 0.0)
    throw std::invalid_argument(
        "vision.roi_tracker.max_predict_shift_px must be finite and >= 0");
  if (roi.enabled) {
    if (roi.model_path.empty())
      throw std::invalid_argument("vision.roi_tracker.model_path must be non-empty when enabled");
    if (config.pipeline_slots != 1)
      throw std::invalid_argument("vision.roi_tracker.enabled requires pipeline_slots=1");
  }
#ifdef NANO_ARMOR_VISION_HAS_PNP
  if (config.enable_pnp) {
    validateCalibrationConfig(config.calibration);
    if (config.calibration.width != config.width || config.calibration.height != config.height)
      throw std::invalid_argument("vision.calibration dimensions must match vision width/height");
  }
#endif
}

struct VisionWorker::Impl {
  mutable std::mutex mutex;
  mutable std::mutex statistics_mutex;
  std::condition_variable wake;
  std::condition_variable result_wake;
  std::optional<VisionRequest> pending;
  std::optional<VisionResult> result;
  VisionWorkerStats stats;
  bool stopping{false};
  bool single_busy{false};
  uint64_t manual_wake_seq{0};
  std::atomic<int> busy_slots{0};
  int pipeline_slots{1};
  bool defer_decode_until_next_forward{false};

  std::unique_ptr<NpuContext> npu;
  std::thread thread;

  struct NpuSlot {
    std::unique_ptr<NpuContext> context;
    bool busy{false};
    explicit NpuSlot(const VisionConfig& config)
        : context(std::make_unique<NpuContext>(config)) {}
  };
  struct NpuJob {
    int slot_index{-1};
    VisionRequest request;
    Clock::time_point started;
    std::unique_ptr<NpuArmorInferenceStart> inference;
    Completed done;
  };

  std::array<std::unique_ptr<NpuSlot>, 2> npu_slots;
  std::deque<std::unique_ptr<NpuJob>> npu_ready;
  std::mutex pipeline_mutex;
  std::condition_variable pipeline_wake;
  std::condition_variable decode_wake;
  bool pipeline_stopping{false};
#ifdef NANO_ARMOR_VISION_DEFER_TEST_HOOKS
  std::atomic<bool> decode_permit{true};
#else
  bool decode_permit{true};
#endif
  std::atomic<bool> decode_active{false};
  std::thread infer_thread;
  std::thread decode_thread;

  explicit Impl(VisionConfig config)
      : pipeline_slots(config.pipeline_slots),
        defer_decode_until_next_forward(config.defer_decode_until_next_forward) {
    if (pipeline_slots == 1) {
      npu = std::make_unique<NpuContext>(std::move(config));
      thread = std::thread([this] { runSingle(); });
    } else {
      for (auto& slot : npu_slots) slot = std::make_unique<NpuSlot>(config);
      startPipelineThreads();
    }
  }

  ~Impl() { stop(); }

  void publish(Completed done, bool clear_single_busy = false, bool notify_waiters = true) {
    std::optional<VisionResult> previous;
    {
      std::lock_guard<std::mutex> statistics_lock(statistics_mutex);
      ++stats.completed;
      stats.failed += !done.result.error.empty();
      stats.full_frames += done.ran_full ? 1u : 0u;
      stats.roi_frames += done.ran_roi ? 1u : 0u;
      stats.roi_fallbacks += done.triggered_roi_fallback ? 1u : 0u;
      stats.last_compute_ms = done.compute_ms;
      stats.max_compute_ms = std::max(stats.max_compute_ms, done.compute_ms);
      std::lock_guard<std::mutex> lock(mutex);
      if (result) ++stats.result_replaced;
      previous = std::move(result);
      result = std::move(done.result);
      if (clear_single_busy) single_busy = false;
    }
    if (notify_waiters) result_wake.notify_all();
  }

  void stop() {
    if (pipeline_slots == 2) {
      stopPipeline();
      return;
    }
    {
      std::lock_guard<std::mutex> lock(mutex);
      stopping = true;
    }
    wake.notify_all();
    result_wake.notify_all();
    if (thread.joinable()) thread.join();
  }

  void runSingle() {
#ifdef __linux__
    if (setpriority(PRIO_PROCESS, 0, 5) == 0) {
      std::lock_guard<std::mutex> lock(statistics_mutex);
      stats.worker_nice = 5;
    }
#endif
    for (;;) {
      std::optional<VisionRequest> job;
      {
        std::unique_lock<std::mutex> lock(mutex);
        wake.wait(lock, [&] { return stopping || pending.has_value(); });
        if (stopping) return;
        job = std::move(pending);
        pending.reset();
        single_busy = true;
      }
      {
        std::lock_guard<std::mutex> lock(statistics_mutex);
        stats.max_inflight = std::max<uint64_t>(stats.max_inflight, 1);
      }
      auto done = processSingleFrame(*job, *npu);
      publish(std::move(done), true, true);
    }
  }

  int freeSlotLocked() const {
    for (int index = 0; index < pipeline_slots; ++index) {
      if (!npu_slots[index]->busy) return index;
    }
    return -1;
  }

  bool decodePermit() const {
#ifdef NANO_ARMOR_VISION_DEFER_TEST_HOOKS
    return decode_permit.load(std::memory_order_acquire);
#else
    return decode_permit;
#endif
  }

  void setDecodePermit(bool permit) {
#ifdef NANO_ARMOR_VISION_DEFER_TEST_HOOKS
    decode_permit.store(permit, std::memory_order_release);
#else
    decode_permit = permit;
#endif
  }

  void markFatal(const char* message) noexcept {
    stopPipelineThreads();
    try {
      std::lock_guard<std::mutex> lock(statistics_mutex);
      ++stats.fatal;
      ++stats.failed;
    } catch (...) {
    }
    try {
      std::lock_guard<std::mutex> lock(statistics_mutex);
      stats.fatal_error = message;
    } catch (...) {
    }
  }

  void stopPipelineThreads() noexcept {
    try {
      {
        std::lock_guard<std::mutex> lock(mutex);
        stopping = true;
      }
      wake.notify_all();
      result_wake.notify_all();
      {
        std::lock_guard<std::mutex> lock(pipeline_mutex);
        pipeline_stopping = true;
        setDecodePermit(true);
      }
      pipeline_wake.notify_all();
      decode_wake.notify_all();
    } catch (...) {
    }
  }

  void joinPipelineThreads() {
    pipeline_wake.notify_all();
    decode_wake.notify_all();
    if (infer_thread.joinable()) infer_thread.join();
    if (decode_thread.joinable()) decode_thread.join();
  }

  void startPipelineThreads() {
    try {
      decode_thread = std::thread([this] {
        try {
          runDecode();
        } catch (const std::exception& error) {
          markFatal(error.what());
        } catch (...) {
          markFatal("npu decode thread failed");
        }
      });
      infer_thread = std::thread([this] {
        try {
          runInfer();
        } catch (const std::exception& error) {
          markFatal(error.what());
        } catch (...) {
          markFatal("npu inference thread failed");
        }
      });
    } catch (...) {
      stopPipelineThreads();
      joinPipelineThreads();
      throw;
    }
  }

  void stopPipeline() {
    stopPipelineThreads();
    joinPipelineThreads();
    std::deque<std::unique_ptr<NpuJob>> discarded;
    {
      std::lock_guard<std::mutex> lock(pipeline_mutex);
      discarded.swap(npu_ready);
    }
    discarded.clear();
  }

  void runInfer() {
#ifdef __linux__
    if (setpriority(PRIO_PROCESS, 0, 5) == 0) {
      std::lock_guard<std::mutex> lock(statistics_mutex);
      stats.worker_nice = 5;
    }
#endif
    bool deferred_decode_active = false;
    auto release_deferred_decode = [&]() noexcept {
      if (!deferred_decode_active) return;
      deferred_decode_active = false;
      try {
#ifdef NANO_ARMOR_VISION_DEFER_TEST_HOOKS
        const auto& config = npu_slots[0]->context->config;
        if (config.test_before_defer_release) config.test_before_defer_release();
        if (config.test_unlocked_defer_release) {
          setDecodePermit(true);
          decode_wake.notify_one();
          if (config.test_after_unlocked_defer_release)
            config.test_after_unlocked_defer_release();
          return;
        }
#endif
        {
          std::lock_guard<std::mutex> lock(pipeline_mutex);
          setDecodePermit(true);
        }
        decode_wake.notify_one();
      } catch (...) {
        markFatal("deferred decode release failed");
        decode_wake.notify_all();
      }
    };
    struct DeferredDecodeGuard {
      std::function<void()> release;
      ~DeferredDecodeGuard() noexcept { release(); }
    } deferred_guard{release_deferred_decode};

    for (;;) {
      int slot_index = -1;
      {
        std::unique_lock<std::mutex> lock(pipeline_mutex);
        pipeline_wake.wait(lock, [&] {
          return pipeline_stopping || freeSlotLocked() >= 0;
        });
        if (pipeline_stopping) return;
        slot_index = freeSlotLocked();
      }

      std::optional<VisionRequest> request;
      {
        std::unique_lock<std::mutex> lock(mutex);
        wake.wait(lock, [&] { return stopping || pending.has_value(); });
        if (stopping) return;
        request = std::move(pending);
        pending.reset();
        busy_slots.fetch_add(1, std::memory_order_release);
      }

      int inflight = 0;
      {
        std::lock_guard<std::mutex> lock(pipeline_mutex);
        if (pipeline_stopping) {
          busy_slots.fetch_sub(1, std::memory_order_release);
          return;
        }
        npu_slots[slot_index]->busy = true;
        for (int index = 0; index < pipeline_slots; ++index)
          if (npu_slots[index]->busy) ++inflight;
      }
      {
        std::lock_guard<std::mutex> lock(statistics_mutex);
        stats.max_inflight = std::max<uint64_t>(stats.max_inflight, inflight);
      }

      auto job = std::make_unique<NpuJob>();
      job->slot_index = slot_index;
      job->request = std::move(*request);
#ifdef NANO_ARMOR_VISION_DEFER_TEST_HOOKS
      const std::uint64_t job_sequence = job->request.sequence;
#endif
      job->started = Clock::now();
      if (deferred_decode_active && !job->request.image && !job->request.direct_frame) {
        release_deferred_decode();
      }
      try {
        auto prepared = prepareFrame(job->request, *npu_slots[slot_index]->context);
        job->done = std::move(prepared.done);
        if (deferred_decode_active && !prepared.can_infer) {
          release_deferred_decode();
        }
        if (prepared.can_infer) {
          job->done.ran_full = true;
          if (decode_active.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(statistics_mutex);
            ++stats.forward_decode_overlap_samples;
          }
          auto inference = [&]() -> NpuArmorInferenceStart {
            if (prepared.direct_frame.has_value()) {
              const auto& direct = *prepared.direct_frame;
              return npu_slots[slot_index]->context->detector.beginInfer(
                  direct.image, direct.rgb_bytes, npu_slots[slot_index]->context->config.decode,
                  [&] { release_deferred_decode(); }, direct.validate_after_read);
            }
            const auto& image = *prepared.image;
            const ArmorPixelLayout layout =
                image.rgb_planar ? ArmorPixelLayout::kRgbPlanar : ArmorPixelLayout::kRgbPacked;
            const ArmorImage view{image.rgb.data(), image.width, image.height, layout};
            return npu_slots[slot_index]->context->detector.beginInfer(
                view, image.rgb.size(), npu_slots[slot_index]->context->config.decode,
                [&] { release_deferred_decode(); });
          }();
          release_deferred_decode();
          if (inference.token) {
            job->inference =
                std::make_unique<NpuArmorInferenceStart>(std::move(inference));
          } else {
            NpuArmorFrameResult rejected;
            rejected.decoded = std::move(inference.validation);
            rejected.stage_ms = inference.stage_ms;
            applyFrameResult(*npu_slots[slot_index]->context, std::move(rejected), job->done);
          }
        }
      } catch (const std::exception& error) {
        release_deferred_decode();
        job->done.result.stamp = job->request.stamp;
        job->done.result.sequence = job->request.sequence;
        job->done.result.error = error.what();
      } catch (...) {
        release_deferred_decode();
        job->done.result.stamp = job->request.stamp;
        job->done.result.sequence = job->request.sequence;
        job->done.result.error = "npu inference failed";
      }

      bool queued = false;
      int ready_size = 0;
      bool defer_this_ready = false;
      bool pending_has_image = false;
      {
        std::lock_guard<std::mutex> lock(mutex);
        pending_has_image =
            pending.has_value() && (pending->image != nullptr || pending->direct_frame.has_value());
      }
      {
        std::lock_guard<std::mutex> lock(pipeline_mutex);
        if (!pipeline_stopping) {
          npu_ready.push_back(std::move(job));
          ready_size = static_cast<int>(npu_ready.size());
          queued = true;
          defer_this_ready =
              defer_decode_until_next_forward && pending_has_image &&
              freeSlotLocked() >= 0;
          setDecodePermit(!defer_this_ready);
        } else {
          npu_slots[slot_index]->busy = false;
          busy_slots.fetch_sub(1, std::memory_order_release);
          setDecodePermit(true);
          pipeline_wake.notify_all();
        }
      }
      if (queued) {
        std::lock_guard<std::mutex> lock(statistics_mutex);
        stats.max_ready = std::max<uint64_t>(stats.max_ready, ready_size);
      }
      if (!queued) return;
      if (defer_this_ready) {
        deferred_decode_active = true;
#ifdef NANO_ARMOR_VISION_DEFER_TEST_HOOKS
        const auto& config = npu_slots[slot_index]->context->config;
        if (config.test_pause_decode_wait_sequence == job_sequence)
          decode_wake.notify_one();
        if (config.test_after_defer_arm) config.test_after_defer_arm();
        if (config.test_defer_arm_delay_ms > 0)
          std::this_thread::sleep_for(
              std::chrono::milliseconds(config.test_defer_arm_delay_ms));
        if (config.test_throw_after_defer_arm)
          throw std::runtime_error("test fatal after defer arm");
#endif
      } else {
        decode_wake.notify_one();
      }
    }
  }

  void runDecode() {
#ifdef __linux__
    if (setpriority(PRIO_PROCESS, 0, 5) == 0) {
      std::lock_guard<std::mutex> lock(statistics_mutex);
      stats.worker_nice = 5;
    }
#endif
    for (;;) {
      std::unique_ptr<NpuJob> job;
      {
        std::unique_lock<std::mutex> lock(pipeline_mutex);
        for (;;) {
          if (pipeline_stopping || (!npu_ready.empty() && decodePermit())) break;
#ifdef NANO_ARMOR_VISION_DEFER_TEST_HOOKS
          if (!npu_ready.empty()) {
            const NpuJob& front = *npu_ready.front();
            const auto& config = npu_slots[front.slot_index]->context->config;
            if (front.request.sequence == config.test_pause_decode_wait_sequence &&
                config.test_before_decode_wait)
              config.test_before_decode_wait();
          }
#endif
          decode_wake.wait(lock);
        }
        if (pipeline_stopping) return;
        job = std::move(npu_ready.front());
        npu_ready.pop_front();
      }

      decode_active.store(true, std::memory_order_release);
      try {
        if (job->inference && job->inference->token) {
          auto& context = *npu_slots[job->slot_index]->context;
#ifdef NANO_ARMOR_VISION_DEFER_TEST_HOOKS
          if (context.config.test_decode_delay_ms > 0)
            std::this_thread::sleep_for(
                std::chrono::milliseconds(context.config.test_decode_delay_ms));
          if (job->request.sequence ==
              static_cast<std::uint64_t>(context.config.test_throw_decode_sequence))
            throw std::runtime_error("test decode failure");
#endif
          auto frame = context.detector.finishInfer(std::move(*job->inference->token));
          applyFrameResult(context, std::move(frame), job->done);
        }
      } catch (const std::exception& error) {
        job->done.result.error = error.what();
      } catch (...) {
        job->done.result.error = "npu decode failed";
      }
      job->done.compute_ms = elapsedMs(job->started);
      job->done.result.compute_ms = job->done.compute_ms;
      decode_active.store(false, std::memory_order_release);
      job->inference.reset();
      bool published = true;
      try {
        publish(std::move(job->done), false, false);
      } catch (...) {
        published = false;
        markFatal("npu result publish failed");
      }
      {
        std::lock_guard<std::mutex> lock(pipeline_mutex);
        npu_slots[job->slot_index]->busy = false;
      }
      busy_slots.fetch_sub(1, std::memory_order_release);
      if (!published) return;
      result_wake.notify_all();
      pipeline_wake.notify_one();
    }
  }
};

VisionWorker::VisionWorker(const VisionConfig& config)
    : impl_(std::make_unique<Impl>(validatedConfig(config))) {}

VisionWorker::~VisionWorker() = default;

bool VisionWorker::submit(VisionRequest request) {
  if (!request.stamp || request.stamp <= last_submitted_) {
    ++submit_invalid_;
    return false;
  }
  std::optional<VisionRequest> previous;
  std::unique_lock<std::mutex> lock(impl_->mutex, std::try_to_lock);
  if (!lock.owns_lock()) {
    ++submit_busy_;
    return false;
  }
  if (impl_->stopping) {
    ++submit_stopped_;
    return false;
  }
  last_submitted_ = request.stamp;
  ++impl_->stats.submitted;
  if (impl_->pending) ++impl_->stats.pending_replaced;
  previous = std::move(impl_->pending);
  impl_->pending = std::move(request);
  lock.unlock();
  impl_->wake.notify_one();
  return true;
}

std::optional<VisionResult> VisionWorker::poll(uint64_t now, uint64_t timeout) {
  std::unique_lock<std::mutex> lock(impl_->mutex, std::try_to_lock);
  if (!lock.owns_lock()) {
    ++poll_busy_;
    return std::nullopt;
  }
  if (!impl_->result) return std::nullopt;
  auto result = std::move(impl_->result);
  impl_->result.reset();
  lock.unlock();
  if (result->stamp > now) {
    ++impl_->stats.future;
    return std::nullopt;
  }
  if (result->stamp <= last_published_ || now - result->stamp > timeout) {
    ++impl_->stats.stale;
    return std::nullopt;
  }
  last_published_ = result->stamp;
  return result;
}

bool VisionWorker::readyForSubmit() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (impl_->stopping || impl_->pending.has_value()) return false;
  if (impl_->pipeline_slots == 1) return !impl_->single_busy;
  return impl_->busy_slots.load(std::memory_order_acquire) < impl_->pipeline_slots;
}

int VisionWorker::inflightCount() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  const int queued = impl_->pending.has_value() ? 1 : 0;
  if (impl_->pipeline_slots == 1) return queued + (impl_->single_busy ? 1 : 0);
  return queued + impl_->busy_slots.load(std::memory_order_acquire);
}

bool VisionWorker::waitForCompleted(uint64_t timeout_us) {
  std::unique_lock<std::mutex> lock(impl_->mutex);
  if (impl_->result.has_value()) return true;
  if (impl_->stopping) return false;
  const uint64_t seen_wake = impl_->manual_wake_seq;
  impl_->result_wake.wait_for(lock, std::chrono::microseconds(timeout_us), [&] {
    return impl_->result.has_value() || impl_->stopping || impl_->manual_wake_seq != seen_wake;
  });
  return impl_->result.has_value();
}

void VisionWorker::wakeWaiters() {
  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    ++impl_->manual_wake_seq;
  }
  impl_->result_wake.notify_all();
}

VisionWorkerStats VisionWorker::stats() const {
  std::scoped_lock lock(impl_->mutex, impl_->statistics_mutex);
  auto result = impl_->stats;
  result.submit_invalid = submit_invalid_;
  result.submit_busy = submit_busy_;
  result.submit_stopped = submit_stopped_;
  result.poll_busy = poll_busy_;
  return result;
}

}  // namespace nano_armor_vision
