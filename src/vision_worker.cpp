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
};

struct NpuContext {
  VisionConfig config;
  NpuArmorDetector detector;
  explicit NpuContext(VisionConfig value)
      : config(std::move(value)), detector(config.model_path, config.library_path) {}
};

struct PreparedFrame {
  std::shared_ptr<const PpmImage> image;
  Completed done;
  bool can_infer{false};
};

PreparedFrame prepareFrame(const VisionRequest& request, const NpuContext& context) {
  PreparedFrame prepared;
  auto& out = prepared.done.result;
  out.stamp = request.stamp;
  out.sequence = request.sequence;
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
      const ArmorImage view{
          prepared.image->rgb.data(), prepared.image->width, prepared.image->height};
      applyFrameResult(
          context,
          context.detector.detect(view, prepared.image->rgb.size(), context.config.decode),
          done);
    }
  } catch (const std::exception& error) {
    done.result.stamp = request.stamp;
    done.result.sequence = request.sequence;
    done.result.error = error.what();
  } catch (...) {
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
  std::optional<VisionRequest> pending;
  std::optional<VisionResult> result;
  VisionWorkerStats stats;
  bool stopping{false};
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

  void publish(Completed done) {
    std::optional<VisionResult> previous;
    {
      std::lock_guard<std::mutex> statistics_lock(statistics_mutex);
      ++stats.completed;
      stats.failed += !done.result.error.empty();
      stats.last_compute_ms = done.compute_ms;
      stats.max_compute_ms = std::max(stats.max_compute_ms, done.compute_ms);
      std::lock_guard<std::mutex> lock(mutex);
      if (result) ++stats.result_replaced;
      previous = std::move(result);
      result = std::move(done.result);
    }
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
      }
      {
        std::lock_guard<std::mutex> lock(statistics_mutex);
        stats.max_inflight = std::max<uint64_t>(stats.max_inflight, 1);
      }
      auto done = processSingleFrame(*job, *npu);
      publish(std::move(done));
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
      }

      int inflight = 0;
      {
        std::lock_guard<std::mutex> lock(pipeline_mutex);
        if (pipeline_stopping) return;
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
      if (deferred_decode_active && !job->request.image) {
        release_deferred_decode();
      }
      try {
        auto prepared = prepareFrame(job->request, *npu_slots[slot_index]->context);
        job->done = std::move(prepared.done);
        if (deferred_decode_active && !prepared.can_infer) {
          release_deferred_decode();
        }
        if (prepared.can_infer) {
          const auto& image = *prepared.image;
          const ArmorImage view{image.rgb.data(), image.width, image.height};
          if (decode_active.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(statistics_mutex);
            ++stats.forward_decode_overlap_samples;
          }
          auto inference = npu_slots[slot_index]->context->detector.beginInfer(
              view, image.rgb.size(), npu_slots[slot_index]->context->config.decode,
              [&] { release_deferred_decode(); });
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
        pending_has_image = pending.has_value() && pending->image != nullptr;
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
        publish(std::move(job->done));
      } catch (...) {
        published = false;
        markFatal("npu result publish failed");
      }
      {
        std::lock_guard<std::mutex> lock(pipeline_mutex);
        npu_slots[job->slot_index]->busy = false;
      }
      if (!published) return;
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
