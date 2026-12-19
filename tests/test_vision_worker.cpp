/**
 * @file test_vision_worker.cpp
 * @brief VisionWorker 的回归测试：覆盖配置校验、单/双槽流水线、最新帧替换与过期判定、
 *        图像几何/元信息/标定校验、颜色过滤、运行库/前向异常处理、以及可选 PnP 集成。
 */
#include "nano_armor_vision/vision_worker.hpp"
#ifdef NANO_ARMOR_VISION_HAS_PNP
#include "nano_armor_vision/armor_pnp.hpp"
#include <opencv2/calib3d.hpp>
#include <Eigen/Geometry>
#endif
#ifdef NANO_ARMOR_VISION_HAS_JSON
#include "nano_armor_vision/config_json.hpp"
#endif

#include <array>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace nano_armor_vision;

namespace {

constexpr int kWidth = 640;
constexpr int kHeight = 480;
#ifdef NANO_ARMOR_VISION_HAS_PNP
constexpr double kFx = 520.0;
constexpr double kFy = 515.0;
constexpr double kCx = 319.5;
constexpr double kCy = 239.5;
const std::array<double, 5> kDistortion{-0.275, 0.115, 0.0013, -0.0008, -0.021};
#endif

std::string ScratchPath(const std::string& name) {
  const auto path = std::filesystem::absolute(name);
  assert(!path.string().empty() && path.string().front() == '/');
  return path.string();
}

std::string ScratchFifoPath(const std::string& name) {
  return (std::filesystem::temp_directory_path() /
          ("nav_worker_" + std::to_string(::getpid()) + "_" + name))
      .string();
}

std::shared_ptr<const PpmImage> BlackImage(int width = kWidth, int height = kHeight) {
  auto image = std::make_shared<PpmImage>();
  image->width = width;
  image->height = height;
  image->rgb.assign(static_cast<std::size_t>(width) * height * 3u, 0);
  return image;
}

struct TensorCandidate {
  int class_id{0};
  int color_id{0};
  float score{0.0f};
  std::array<std::array<double, 2>, 4> pixels{};
};

constexpr std::array<int, 4> kProjectToRawPoint{1, 0, 3, 2};

std::vector<float> BuildTensor(const std::vector<TensorCandidate>& candidates,
                               std::size_t stride = kArmorCandidateCount) {
  std::vector<float> tensor(static_cast<std::size_t>(kArmorFeatureCount) * stride, 0.0f);
  for (std::size_t index = 0; index < candidates.size(); ++index) {
    const auto& candidate = candidates[index];
    tensor[(candidate.color_id == 0 ? 0u : 1u) * stride + index] = 1.0f;
    tensor[(4u + static_cast<std::size_t>(candidate.class_id)) * stride + index] = candidate.score;
    for (int point = 0; point < 4; ++point) {
      const auto raw = static_cast<std::size_t>(kProjectToRawPoint[point]);
      tensor[(13u + raw * 2u) * stride + index] =
          static_cast<float>(candidate.pixels[point][0]);
      tensor[(13u + raw * 2u + 1u) * stride + index] =
          static_cast<float>(candidate.pixels[point][1]);
    }
  }
  return tensor;
}

std::vector<TensorCandidate> HeavyCandidates(float top_score) {
  std::vector<TensorCandidate> candidates;
  candidates.reserve(6300);
  candidates.push_back({3, 0, top_score,
                        {{{280.0, 260.0}, {280.0, 220.0}, {360.0, 220.0}, {360.0, 260.0}}}});
  for (int index = 0; index < 6299; ++index) {
    const double x = 10.0 + (index % 90) * 7.0;
    const double y = 10.0 + (index / 90) * 6.0;
    candidates.push_back({3, 0, 0.51f + static_cast<float>(index % 10) * 0.003f,
                          {{{x, y + 4.0}, {x, y}, {x + 3.0, y}, {x + 3.0, y + 4.0}}}});
  }
  return candidates;
}

std::string WriteTensor(const std::string& path, const std::vector<float>& tensor) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(tensor.data()),
            static_cast<std::streamsize>(tensor.size() * sizeof(float)));
  out.close();
  assert(out.good());
  std::error_code error;
  const auto size = std::filesystem::file_size(path, error);
  assert(!error && size == tensor.size() * sizeof(float));
  return path;
}

void WriteTensorFifo(const std::string& path, const std::vector<float>& tensor) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
  int descriptor = -1;
  while (std::chrono::steady_clock::now() < deadline) {
    descriptor = open(path.c_str(), O_WRONLY | O_NONBLOCK);
    if (descriptor >= 0) break;
    if (errno != ENXIO) throw std::runtime_error("open tensor FIFO failed");
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  assert(descriptor >= 0);
  const auto* data = reinterpret_cast<const char*>(tensor.data());
  const std::size_t bytes = tensor.size() * sizeof(float);
  std::size_t written = 0;
  while (written < bytes) {
    const ssize_t count = write(descriptor, data + written, bytes - written);
    if (count > 0) {
      written += static_cast<std::size_t>(count);
    } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } else {
      close(descriptor);
      throw std::runtime_error("write tensor FIFO failed");
    }
  }
  assert(close(descriptor) == 0);
}

std::size_t TraceCount(const std::string& path, const std::string& needle) {
  std::ifstream input(path);
  std::size_t count = 0;
  for (std::string line; std::getline(input, line);)
    if (line.find(needle) != std::string::npos) ++count;
  return count;
}

bool WaitForTrace(const std::string& path, const std::string& needle, std::size_t count) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
  while (std::chrono::steady_clock::now() < deadline) {
    if (TraceCount(path, needle) >= count) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return false;
}

#ifdef NANO_ARMOR_VISION_HAS_PNP
const std::array<Eigen::Vector3d, 4> kSmallPlate{
    Eigen::Vector3d(-0.075, 0.055, 0.0), Eigen::Vector3d(-0.090, -0.055, 0.0),
    Eigen::Vector3d(0.090, -0.055, 0.0), Eigen::Vector3d(0.075, 0.055, 0.0)};
const std::array<Eigen::Vector3d, 4> kLargePlate{
    Eigen::Vector3d(-0.1125, 0.055, 0.0), Eigen::Vector3d(-0.135, -0.055, 0.0),
    Eigen::Vector3d(0.135, -0.055, 0.0), Eigen::Vector3d(0.1125, 0.055, 0.0)};
const Eigen::Vector3d kBoardCameraM{0.031, -0.024, 0.76};
const Eigen::Vector3d kCameraToBodyTranslationM{0.05, 0.01, -0.02};

Eigen::Matrix3d CameraToBodyRotation() {
  Eigen::Matrix3d canonical;
  canonical << 0, 0, 1, -1, 0, 0, 0, -1, 0;
  const Eigen::Matrix3d mount =
      Eigen::AngleAxisd(10.0 * CV_PI / 180.0, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  return mount * canonical;
}

Eigen::Vector3d BoardBodyM() {
  return CameraToBodyRotation() * kBoardCameraM + kCameraToBodyTranslationM;
}

std::array<std::array<double, 2>, 4> ProjectPlate(
    const std::array<Eigen::Vector3d, 4>& object_points,
    const Eigen::Vector3d& camera_position = kBoardCameraM) {
  const cv::Matx33d cam(kFx, 0, kCx, 0, kFy, kCy, 0, 0, 1);
  const cv::Matx<double, 1, 5> dist(kDistortion[0], kDistortion[1], kDistortion[2],
                                    kDistortion[3], kDistortion[4]);
  const double roll = 8.0 * CV_PI / 180.0;
  const double pitch = -12.0 * CV_PI / 180.0;
  const double yaw = 17.0 * CV_PI / 180.0;
  const cv::Matx33d rx(1, 0, 0, 0, std::cos(roll), -std::sin(roll), 0, std::sin(roll), std::cos(roll));
  const cv::Matx33d ry(std::cos(pitch), 0, std::sin(pitch), 0, 1, 0, -std::sin(pitch), 0, std::cos(pitch));
  const cv::Matx33d rz(std::cos(yaw), -std::sin(yaw), 0, std::sin(yaw), std::cos(yaw), 0, 0, 0, 1);
  cv::Vec3d rvec;
  cv::Rodrigues(rz * ry * rx, rvec);
  std::vector<cv::Point3d> obj;
  for (const auto& p : object_points) obj.emplace_back(p.x(), p.y(), p.z());
  std::vector<cv::Point2d> img;
  cv::projectPoints(obj, rvec,
                    cv::Vec3d(camera_position.x(), camera_position.y(), camera_position.z()),
                    cam, dist, img);
  std::array<std::array<double, 2>, 4> pixels{};
  for (int i = 0; i < 4; ++i) pixels[i] = {img[i].x, img[i].y};
  return pixels;
}
#endif

VisionConfig BaseConfig(const std::string& model_path) {
  VisionConfig config;
  config.model_path = model_path;
  config.library_path = MOCK_CVIRUNTIME_PATH;
  config.width = kWidth;
  config.height = kHeight;
  config.decode.my_color = ArmorSelfColor::kBoth;
#ifdef NANO_ARMOR_VISION_HAS_PNP
  config.enable_pnp = true;
  config.calibration.width = kWidth;
  config.calibration.height = kHeight;
  config.calibration.fx_px = kFx;
  config.calibration.fy_px = kFy;
  config.calibration.cx_px = kCx;
  config.calibration.cy_px = kCy;
  config.calibration.distortion = kDistortion;
  config.calibration.small_object_points_m = kSmallPlate;
  config.calibration.large_object_points_m = kLargePlate;
  config.calibration.object_points_definition = "plate center";
  config.calibration.camera_to_body_rotation = CameraToBodyRotation();
  config.calibration.camera_to_body_translation_m = kCameraToBodyTranslationM;
#endif
  return config;
}

VisionRequest MakeRequest(uint64_t stamp, std::shared_ptr<const PpmImage> image) {
  VisionRequest request;
  request.stamp = stamp;
  request.sequence = stamp;
  request.image = std::move(image);
  request.verify_metadata = false;
#ifdef NANO_ARMOR_VISION_HAS_PNP
  request.verify_camera = true;
  request.camera.width = kWidth;
  request.camera.height = kHeight;
  request.camera.fx_px = kFx;
  request.camera.fy_px = kFy;
  request.camera.cx_px = kCx;
  request.camera.cy_px = kCy;
  request.camera.distortion = kDistortion;
#endif
  return request;
}

std::optional<VisionResult> Wait(VisionWorker& worker, uint64_t stamp) {
  const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (std::chrono::steady_clock::now() < end) {
    auto result = worker.poll(stamp, 30000000);
    if (result && result->stamp == stamp) return result;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return std::nullopt;
}

void WaitForCompleted(VisionWorker& worker, uint64_t completed) {
  const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (std::chrono::steady_clock::now() < end) {
    if (worker.stats().completed >= completed) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  assert(false);
}

std::optional<VisionResult> PollRetry(VisionWorker& worker, uint64_t now, uint64_t timeout) {
  for (;;) {
    const auto busy = worker.stats().poll_busy;
    auto result = worker.poll(now, timeout);
    if (result || worker.stats().poll_busy == busy) return result;
    std::this_thread::yield();
  }
}

std::optional<VisionResult> RunFrame(VisionWorker& worker, uint64_t stamp) {
  auto request = MakeRequest(stamp, BlackImage());
  while (!worker.submit(request)) std::this_thread::yield();
  return Wait(worker, stamp);
}

template <typename F>
void ExpectThrows(const char* name, F&& operation) {
  bool threw = false;
  try {
    operation();
  } catch (const std::exception&) {
    threw = true;
  }
  if (!threw) {
    std::cerr << "expected rejection: " << name << std::endl;
    std::exit(1);
  }
}

void CheckConfigValidation() {
  auto config = BaseConfig("detector-u8");
  validateVisionConfig(config);

  auto empty_model = config;
  empty_model.model_path.clear();
  ExpectThrows("empty_model", [&] { validateVisionConfig(empty_model); });

  auto unspecified_color = config;
  unspecified_color.decode.my_color = kArmorSelfColorUnspecified;
  ExpectThrows("unspecified_color", [&] { validateVisionConfig(unspecified_color); });

  auto zero_slots = config;
  zero_slots.pipeline_slots = 0;
  ExpectThrows("zero_slots", [&] { validateVisionConfig(zero_slots); });

  auto defer_single = config;
  defer_single.defer_decode_until_next_forward = true;
  ExpectThrows("defer_single_slot", [&] { validateVisionConfig(defer_single); });

  auto roi_no_model = config;
  roi_no_model.roi_tracker.enabled = true;
  ExpectThrows("roi_no_model", [&] { validateVisionConfig(roi_no_model); });

  auto roi_two_slots = config;
  roi_two_slots.pipeline_slots = 2;
  roi_two_slots.roi_tracker.enabled = true;
  roi_two_slots.roi_tracker.model_path = "roi256-bf16";
  ExpectThrows("roi_two_slots", [&] { validateVisionConfig(roi_two_slots); });

  auto roi_bad_scale = config;
  roi_bad_scale.roi_tracker.expand_scale = 0.5f;
  ExpectThrows("roi_bad_scale", [&] { validateVisionConfig(roi_bad_scale); });

  auto roi_bad_minmax = config;
  roi_bad_minmax.roi_tracker.min_size_px = 300;
  roi_bad_minmax.roi_tracker.max_size_px = 200;
  ExpectThrows("roi_bad_minmax", [&] { validateVisionConfig(roi_bad_minmax); });

#if defined(NANO_ARMOR_VISION_HAS_PNP) && defined(NANO_ARMOR_VISION_HAS_JSON)
  nlohmann::json valid;
  valid["model_path"] = "detector-u8";
  valid["width"] = kWidth;
  valid["height"] = kHeight;
  valid["fx_px"] = kFx;
  valid["fy_px"] = kFy;
  valid["cx_px"] = kCx;
  valid["cy_px"] = kCy;
  valid["distortion"] = kDistortion;
  valid["small_object_points_m"] = nlohmann::json::array();
  valid["large_object_points_m"] = nlohmann::json::array();
  for (const auto& plate : {kSmallPlate, kLargePlate}) {
    auto& target = plate == kSmallPlate ? valid["small_object_points_m"]
                                        : valid["large_object_points_m"];
    for (const auto& point : plate) target.push_back({point.x(), point.y(), point.z()});
  }
  valid["object_points_definition"] = "plate center";
  nlohmann::json rotation = nlohmann::json::array();
  const Eigen::Matrix3d matrix = CameraToBodyRotation();
  for (int r = 0; r < 3; ++r) rotation.push_back({matrix(r, 0), matrix(r, 1), matrix(r, 2)});
  valid["camera_to_body_rotation"] = rotation;
  valid["camera_to_body_translation_m"] = {
      kCameraToBodyTranslationM.x(), kCameraToBodyTranslationM.y(), kCameraToBodyTranslationM.z()};
  valid["my_color"] = 2;

  const auto parsed = parseVisionConfig(valid);
  assert(parsed.pipeline_slots == 1);
  assert(!parsed.defer_decode_until_next_forward);
  assert(parsed.enable_pnp);

  auto two_slots = valid;
  two_slots["pipeline_slots"] = 2;
  two_slots["defer_decode_until_next_forward"] = true;
  assert(parseVisionConfig(two_slots).defer_decode_until_next_forward);

  auto with_roi = valid;
  with_roi["roi_tracker"] = {
      {"enabled", true},
      {"model_path", "roi256-bf16"},
      {"expand_scale", 2.5},
      {"min_size_px", 256},
      {"max_size_px", 384},
      {"max_misses", 1},
      {"full_refresh_frames", 12},
      {"max_reproj_error_px", 5.0},
      {"velocity_gain", 0.5},
      {"max_predict_shift_px", 64.0},
  };
  const auto parsed_roi = parseVisionConfig(with_roi);
  assert(parsed_roi.roi_tracker.enabled);
  assert(parsed_roi.roi_tracker.model_path == "roi256-bf16");
  assert(parsed_roi.roi_tracker.min_size_px == 256);
  assert(parsed_roi.roi_tracker.max_size_px == 384);
  assert(parsed_roi.roi_tracker.full_refresh_frames == 12);

  auto bad_roi_json = valid;
  bad_roi_json["roi_tracker"] = {{"enabled", true}};
  ExpectThrows("bad_roi_json_missing_model", [&] { parseVisionConfig(bad_roi_json); });

  auto valid_classes = valid;
  valid_classes["allowed_class_ids"] = {0, 1, 3, 8};
  const auto parsed_classes = parseVisionConfig(valid_classes);
  assert((parsed_classes.calibration.allowed_class_ids == std::vector<int>{0, 1, 3, 8}));

  auto pos_overflow_class = valid;
  pos_overflow_class["allowed_class_ids"] = {4294967296LL};
  ExpectThrows("allowed_class_pos_overflow", [&] { parseVisionConfig(pos_overflow_class); });

  auto neg_overflow_class = valid;
  neg_overflow_class["allowed_class_ids"] = {-4294967296LL};
  ExpectThrows("allowed_class_neg_overflow", [&] { parseVisionConfig(neg_overflow_class); });

  auto overflow_color = valid;
  overflow_color["my_color"] = 4294967296u;
  ExpectThrows("my_color_overflow", [&] { parseVisionConfig(overflow_color); });

  auto no_color = valid;
  no_color.erase("my_color");
  ExpectThrows("missing_my_color", [&] { parseVisionConfig(no_color); });

  auto reflected = config;
  reflected.calibration.camera_to_body_rotation.row(0) *= -1.0;
  ExpectThrows("reflected_rotation", [&] { validateVisionConfig(reflected); });
#endif
  std::cout << "worker config validation ok\n";
}

#ifdef NANO_ARMOR_VISION_HAS_PNP
void CheckPnpPipelineAndSelection() {
  const std::string tensor_path = ScratchPath("nav_worker_small_large.f32");
  const auto small = ProjectPlate(kSmallPlate);
  const Eigen::Vector3d kLargeCam = kBoardCameraM + Eigen::Vector3d(0.30, 0.12, 0.06);
  const auto large = ProjectPlate(kLargePlate, kLargeCam);

  WriteTensor(tensor_path, BuildTensor({{3, 0, 0.9f, small}}));
  VisionWorker worker(BaseConfig("tensor-file:" + tensor_path));
  const auto r1 = RunFrame(worker, 1000000);
  assert(r1 && r1->frame_valid && r1->error.empty());
  assert(r1->detections.size() == 1);
  assert(r1->pnp_attempted && r1->pnp_ms >= 0.0);
  assert(r1->pose.pnp_valid && r1->pose.selected_class_id == 3 && r1->pose.selected_size == 0);
  assert((r1->pose.pnp.position_camera_m - kBoardCameraM).norm() < 1e-4);
  assert((r1->pose.position_body_m - BoardBodyM()).norm() < 1e-4);

  const std::array<std::array<double, 2>, 4> collinear{
      {{40.0, 100.0}, {70.0, 100.0}, {100.0, 100.0}, {130.0, 100.0}}};
  WriteTensor(tensor_path, BuildTensor({{3, 0, 0.95f, collinear}, {1, 1, 0.8f, large}}));
  const auto r2 = RunFrame(worker, 1000001);
  assert(r2 && r2->detections.size() == 2 && r2->pose.pnp_valid);
  assert(r2->pose.selected_class_id == 1 && r2->pose.selected_size == 1);
  assert((r2->pose.pnp.position_camera_m - kLargeCam).norm() < 1e-4);

  auto wrong_cam = MakeRequest(1000002, BlackImage());
  wrong_cam.camera.fx_px = kFx + 1.0;
  while (!worker.submit(wrong_cam)) std::this_thread::yield();
  const auto r3 = Wait(worker, wrong_cam.stamp);
  assert(r3 && r3->frame_valid && r3->error == "camera_calibration_mismatch");
  assert(!r3->pnp_attempted && !r3->pose.pnp_valid);

  std::filesystem::remove(tensor_path);
  std::cout << "worker pnp selection ok\n";
}
#endif

void CheckMetadataGeometryColorAndFailures() {
  const std::string tensor_path = ScratchPath("nav_worker_meta.f32");
  WriteTensor(tensor_path, BuildTensor({{3, 0, 0.9f,
                                         {{{280.0, 260.0}, {280.0, 220.0},
                                           {360.0, 220.0}, {360.0, 260.0}}}}}));
  auto cfg = BaseConfig("tensor-file:" + tensor_path);
  cfg.decode.my_color = ArmorSelfColor::kBlue;
  VisionWorker blue_worker(cfg);
  const auto filtered = RunFrame(blue_worker, 2000000);
  assert(filtered && filtered->frame_valid && filtered->detections.empty());

  cfg.decode.my_color = ArmorSelfColor::kRed;
  VisionWorker worker(cfg);
  auto bad_size = MakeRequest(2000001, BlackImage(320, 160));
  while (!worker.submit(bad_size)) std::this_thread::yield();
  const auto geom_err = Wait(worker, bad_size.stamp);
  assert(geom_err && geom_err->frame_valid && geom_err->error == "image_geometry_mismatch");

  auto bad_meta = MakeRequest(2000002, BlackImage());
  bad_meta.verify_metadata = true;
  auto img = std::make_shared<PpmImage>(*bad_meta.image);
  img->timestamp_us = 2000002;
  img->frame_seq = 999;
  bad_meta.image = img;
  while (!worker.submit(bad_meta)) std::this_thread::yield();
  const auto meta_err = Wait(worker, bad_meta.stamp);
  assert(meta_err && !meta_err->frame_valid && meta_err->error == "camera_frame_mismatch");

  auto bad_lib = BaseConfig("detector-u8");
  bad_lib.library_path = "/nonexistent/libcviruntime.so";
  ExpectThrows("missing_lib", [&] { VisionWorker w(bad_lib); });

  const std::string missing = ScratchPath("nav_worker_missing") + "/missing.f32";
  VisionWorker fwd_fail(BaseConfig("tensor-file:" + missing));
  const auto err_res = RunFrame(fwd_fail, 2000003);
  assert(err_res && err_res->frame_valid && err_res->error.find("Forward") != std::string::npos);

  std::filesystem::remove(tensor_path);
  std::cout << "metadata/geometry/color/failure ok\n";
}

void CheckAsyncReplacementAndStaleness() {
  const std::string tensor_path = ScratchPath("nav_worker_async.f32");
  WriteTensor(tensor_path, BuildTensor({{3, 0, 0.9f,
                                         {{{280.0, 260.0}, {280.0, 220.0},
                                           {360.0, 220.0}, {360.0, 260.0}}}}}));
  VisionWorker worker(BaseConfig("tensor-file:" + tensor_path));
  uint64_t latest = 7000000;
  for (int i = 0; i < 60; ++i) {
    latest += 20000;
    auto req = MakeRequest(latest, BlackImage());
    while (!worker.submit(req)) std::this_thread::yield();
  }
  const auto last = Wait(worker, latest);
  assert(last && last->frame_valid && last->detections.size() == 1);
  const auto snapshot = worker.stats();
  assert(snapshot.submitted == 60);
  assert(snapshot.completed + snapshot.pending_replaced == snapshot.submitted);

  auto future = MakeRequest(latest + 20000, BlackImage());
  while (!worker.submit(future)) std::this_thread::yield();
  WaitForCompleted(worker, snapshot.completed + 1);
  assert(!PollRetry(worker, future.stamp - 1, 1000000));
  assert(worker.stats().future == 1);

  auto stale = MakeRequest(latest + 40000, BlackImage());
  while (!worker.submit(stale)) std::this_thread::yield();
  WaitForCompleted(worker, snapshot.completed + 2);
  assert(!PollRetry(worker, stale.stamp + 101, 100));
  assert(worker.stats().stale == 1);

  assert(!worker.submit(MakeRequest(latest, BlackImage())));
  assert(worker.stats().submit_invalid == 1);
  std::filesystem::remove(tensor_path);
  std::cout << "async replacement and staleness ok\n";
}

void CheckTwoSlotPipelineAndShutdown() {
  const std::string fifo_path = ScratchFifoPath("two_slot.fifo");
  const std::string trace_path = ScratchPath("nav_two_slot.trace");
  std::filesystem::remove(fifo_path);
  std::filesystem::remove(trace_path);
  assert(mkfifo(fifo_path.c_str(), 0600) == 0);

  const auto t1 = BuildTensor(HeavyCandidates(0.99f));
  const auto t2 = BuildTensor(HeavyCandidates(0.61f));
  auto r1_req = MakeRequest(11000000, BlackImage());
  auto r2_req = MakeRequest(11000001, BlackImage());

  const char* prev = std::getenv("NPU_RUNTIME_MOCK_TRACE");
  const std::string prev_str = prev == nullptr ? std::string() : prev;
  setenv("NPU_RUNTIME_MOCK_TRACE", trace_path.c_str(), 1);

  auto config = BaseConfig("tensor-file:" + fifo_path);
  config.pipeline_slots = 2;
  {
    VisionWorker worker(config);
    std::exception_ptr writer_err;
    std::thread writer([&] {
      try {
        WriteTensorFifo(fifo_path, t1);
        assert(WaitForTrace(trace_path, "tensor_ptr", 2));
        WriteTensorFifo(fifo_path, t2);
      } catch (...) {
        writer_err = std::current_exception();
      }
    });
    assert(worker.submit(r1_req));
    assert(WaitForTrace(trace_path, "forward", 1));
    assert(worker.submit(r2_req));
    const auto r1 = Wait(worker, r1_req.stamp);
    const auto r2 = Wait(worker, r2_req.stamp);
    writer.join();
    if (writer_err) std::rethrow_exception(writer_err);
    assert(r1 && r2 && r1->frame_valid && r2->frame_valid);
    assert(std::abs(r1->detections.front().score - 0.99f) < 1e-6f);
    assert(std::abs(r2->detections.front().score - 0.61f) < 1e-6f);
    const auto s = worker.stats();
    assert(s.max_inflight == 2 && s.max_ready <= 2 && s.fatal == 0);
  }

  const std::string shutdown_tensor = ScratchPath("nav_shutdown.f32");
  const std::string shutdown_trace = ScratchPath("nav_shutdown.trace");
  std::filesystem::remove(shutdown_trace);
  WriteTensor(shutdown_tensor, BuildTensor(HeavyCandidates(0.93f)));
  setenv("NPU_RUNTIME_MOCK_TRACE", shutdown_trace.c_str(), 1);
  auto shutdown_cfg = BaseConfig("tensor-file:" + shutdown_tensor);
  shutdown_cfg.pipeline_slots = 2;
  auto sw = std::make_unique<VisionWorker>(shutdown_cfg);
  assert(sw->submit(MakeRequest(13000000, BlackImage())));
  assert(WaitForTrace(shutdown_trace, "forward", 1));
  assert(sw->submit(MakeRequest(13000001, BlackImage())));
  sw.reset();

  if (prev != nullptr)
    setenv("NPU_RUNTIME_MOCK_TRACE", prev_str.c_str(), 1);
  else
    unsetenv("NPU_RUNTIME_MOCK_TRACE");

  std::filesystem::remove(fifo_path);
  std::filesystem::remove(trace_path);
  std::filesystem::remove(shutdown_tensor);
  std::filesystem::remove(shutdown_trace);
  std::cout << "two-slot pipeline and shutdown ok\n";
}

void CheckDirectFrameAndCompletionWakeup() {
  const std::string tensor_path = ScratchPath("nav_direct_wake.f32");
  WriteTensor(tensor_path, BuildTensor(HeavyCandidates(0.91f)));
  VisionWorker worker(BaseConfig("tensor-file:" + tensor_path));
  assert(worker.readyForSubmit());

  // 验证 wakeWaiters 能立即打断长超时阻塞等待。
  std::thread waker([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    worker.wakeWaiters();
  });
  const auto wake_begin = std::chrono::steady_clock::now();
  const bool got_on_wake = worker.waitForCompleted(500000);
  const double wake_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wake_begin)
          .count();
  waker.join();
  assert(!got_on_wake);
  assert(wake_ms < 200.0);

  // 1) 直读 planar 帧正常推理并立刻唤醒等待者。
  auto backing = std::make_shared<std::vector<uint8_t>>(640 * 480 * 3, 42);
  VisionRequest direct_ok;
  direct_ok.stamp = 21000000;
  direct_ok.sequence = 1;
  direct_ok.verify_metadata = false;
  ArmorDirectFrame df_ok;
  df_ok.image = ArmorImage{backing->data(), 640, 480, ArmorPixelLayout::kRgbPlanar};
  df_ok.rgb_bytes = backing->size();
  df_ok.owner = backing;
  df_ok.validate_before_read = [] { return true; };
  df_ok.validate_after_read = [] { return true; };
  direct_ok.direct_frame = df_ok;
  assert(worker.submit(std::move(direct_ok)));
  assert(worker.waitForCompleted(1000000));
  const auto r_ok = worker.poll(21000000, 1000000);
  assert(r_ok && r_ok->frame_valid && r_ok->error.empty());
  assert(!r_ok->detections.empty());
  assert(std::abs(r_ok->detections.front().score - 0.91f) < 1e-6f);
  assert(worker.readyForSubmit());

  // 2) 预处理后 Seqlock 撕裂检测拒绝进入 forward，且不破坏下一帧。
  VisionRequest direct_torn;
  direct_torn.stamp = 21000001;
  direct_torn.sequence = 2;
  direct_torn.verify_metadata = false;
  ArmorDirectFrame df_torn = df_ok;
  df_torn.validate_after_read = [] { return false; };
  direct_torn.direct_frame = df_torn;
  assert(worker.submit(std::move(direct_torn)));
  assert(worker.waitForCompleted(1000000));
  const auto r_torn = worker.poll(21000001, 1000000);
  assert(r_torn && r_torn->frame_valid && r_torn->error == "camera_frame_torn");
  assert(r_torn->stage_ms[1] < 0.0);  // 未执行 forward
  assert(worker.readyForSubmit());

  // 3) 撕裂后的下一帧仍可正常推理。
  VisionRequest after_torn;
  after_torn.stamp = 21000002;
  after_torn.sequence = 3;
  after_torn.verify_metadata = false;
  after_torn.direct_frame = df_ok;
  assert(worker.submit(std::move(after_torn)));
  assert(worker.waitForCompleted(1000000));
  const auto r_next = worker.poll(21000002, 1000000);
  assert(r_next && r_next->frame_valid && r_next->error.empty());

  std::filesystem::remove(tensor_path);
  std::cout << "direct frame and completion wakeup ok\n";
}

void CheckDualModelRoiTracker() {
  const std::string full_tensor_path = ScratchPath("nav_dual_full.f32");
  const std::string roi_tensor_path = ScratchPath("nav_dual_roi.f32");

#ifdef NANO_ARMOR_VISION_HAS_PNP
  const auto full_pixels = ProjectPlate(kSmallPlate, kBoardCameraM);
#else
  const std::array<std::array<double, 2>, 4> full_pixels{
      {{280.0, 260.0}, {280.0, 220.0}, {360.0, 220.0}, {360.0, 260.0}}};
#endif
  // 计算预期 1:1 256x256 ROI 左上角，用于在 ROI 局部坐标系内构造精确投影输出。
  double min_x = 1e9, min_y = 1e9, max_x = -1e9, max_y = -1e9;
  for (const auto& pt : full_pixels) {
    min_x = std::min(min_x, pt[0]);
    min_y = std::min(min_y, pt[1]);
    max_x = std::max(max_x, pt[0]);
    max_y = std::max(max_y, pt[1]);
  }
  const double cx = 0.5 * (min_x + max_x);
  const double cy = 0.5 * (min_y + max_y);
  const int expected_rx = std::clamp(static_cast<int>(std::lround(cx - 128.0)), 0, kWidth - 256);
  const int expected_ry = std::clamp(static_cast<int>(std::lround(cy - 128.0)), 0, kHeight - 256);

  auto shiftToRoi = [](const std::array<std::array<double, 2>, 4>& pts, int rx, int ry) {
    std::array<std::array<double, 2>, 4> local{};
    for (int i = 0; i < 4; ++i) {
      local[i] = {pts[i][0] - static_cast<double>(rx), pts[i][1] - static_cast<double>(ry)};
    }
    return local;
  };

  WriteTensor(full_tensor_path, BuildTensor({{3, 0, 0.93f, full_pixels}}, 6300));
  WriteTensor(roi_tensor_path,
              BuildTensor({{3, 0, 0.94f, shiftToRoi(full_pixels, expected_rx, expected_ry)}},
                          1344));

  VisionConfig config = BaseConfig("tensor-file:" + full_tensor_path);
  config.roi_tracker.enabled = true;
  config.roi_tracker.model_path = "roi256-tensor-file:" + roi_tensor_path;
  config.roi_tracker.expand_scale = 2.0f;
  config.roi_tracker.min_size_px = 0;  // 自动采用 256x256 1:1 裁切
  config.roi_tracker.max_misses = 1;
  config.roi_tracker.full_refresh_frames = 2;
  config.roi_tracker.max_reproj_error_px = 4.0;
  VisionWorker worker(config);

  auto backing = std::make_shared<std::vector<uint8_t>>(kWidth * kHeight * 3u, 64);
  auto makeDirectReq = [&](uint64_t stamp, uint64_t seq, bool after_ok) {
    VisionRequest req = MakeRequest(stamp, nullptr);
    req.sequence = seq;
    ArmorDirectFrame df;
    df.image = ArmorImage{backing->data(), kWidth, kHeight, ArmorPixelLayout::kRgbPlanar};
    df.rgb_bytes = backing->size();
    df.owner = backing;
    df.validate_before_read = [] { return true; };
    df.validate_after_read = [after_ok] { return after_ok; };
    req.direct_frame = df;
    return req;
  };
  auto runDirect = [&](uint64_t stamp, uint64_t seq, bool after_ok = true) {
    assert(worker.submit(makeDirectReq(stamp, seq, after_ok)));
    assert(worker.waitForCompleted(2000000));
    auto res = worker.poll(stamp, 2000000);
    assert(res.has_value() && res->stamp == stamp);
    return *res;
  };

  // Frame 1 (SEARCH): 走全图 640x480 模型并锁定。
  const auto f1 = runDirect(30000000, 1);
  assert(f1.error.empty() && !f1.used_roi_model && f1.roi_rect.empty());
  assert(f1.detections.size() == 1u);
#ifdef NANO_ARMOR_VISION_HAS_PNP
  assert(f1.pose.pnp_valid);
#endif

  // Frame 2 (LOCKED): 自动切换 256x256 ROI 模型，原图坐标还原后 PnP 位姿一致。
  const auto f2 = runDirect(30033000, 2);
  assert(f2.error.empty() && f2.used_roi_model);
  assert(f2.roi_rect.x == expected_rx && f2.roi_rect.y == expected_ry &&
         f2.roi_rect.width == 256 && f2.roi_rect.height == 256);
  assert(f2.detections.size() == 1u);
#ifdef NANO_ARMOR_VISION_HAS_PNP
  assert(f2.pose.pnp_valid);
  assert((f2.pose.pnp.position_camera_m - kBoardCameraM).norm() < 1e-4);
  assert((f2.pose.position_body_m - BoardBodyM()).norm() < 1e-4);
#endif

  // Frame 3 (LOCKED + Seqlock 撕裂): 瞬态跳过，不丢锁也不消耗周期复核计数。
  const auto f3 = runDirect(30066000, 3, false);
  assert(f3.error == "camera_frame_torn" && f3.used_roi_model);

  // Frame 4 (LOCKED): 撕裂后仍保持 ROI 锁定；完成后达到 full_refresh_frames=2，触发下一帧全图复核。
  const auto f4 = runDirect(30099000, 4);
  assert(f4.error.empty() && f4.used_roi_model);
  assert(f4.detections.size() == 1u);

  // Frame 5 (VERIFY): 周期复核走全图模型并续锁。
  const auto f5 = runDirect(30132000, 5);
  assert(f5.error.empty() && !f5.used_roi_model && f5.roi_rect.empty());
  assert(f5.detections.size() == 1u);

#ifdef NANO_ARMOR_VISION_HAS_PNP
  // Frame 6 (LOCKED -> PnP 重投影误差超门限): 立刻脱锁回全图。
  auto bad_corners = shiftToRoi(full_pixels, expected_rx, expected_ry);
  bad_corners[0][0] -= 30.0;
  bad_corners[2][1] += 28.0;
  WriteTensor(roi_tensor_path, BuildTensor({{3, 0, 0.92f, bad_corners}}, 1344));
  const auto f6 = runDirect(30165000, 6);
  assert(f6.error.empty() && f6.used_roi_model);
  assert(!f6.pose.pnp_valid || f6.pose.pnp.reprojection_error_px > 4.0);

  // Frame 7 (SEARCH): 误差超限后强制回到全图重新锁定。
  const auto f7 = runDirect(30198000, 7);
  assert(f7.error.empty() && !f7.used_roi_model);
#endif

  // 连续空检超过 max_misses=1：首帧滑行并放大 ROI，次帧脱锁回全图。
  WriteTensor(roi_tensor_path, BuildTensor({}, 1344));
  const auto m1 = runDirect(30231000, 8);
  assert(m1.error.empty() && m1.used_roi_model && m1.detections.empty());
  const auto m2 = runDirect(30264000, 9);
  assert(m2.error.empty() && m2.used_roi_model && m2.detections.empty());
  assert(m2.roi_rect.width >= m1.roi_rect.width);
  const auto back_full = runDirect(30297000, 10);
  assert(back_full.error.empty() && !back_full.used_roi_model);

  const auto st = worker.stats();
  assert(st.full_frames >= 3u);
  assert(st.roi_frames >= 5u);
  assert(st.roi_fallbacks >= 2u);

  std::filesystem::remove(full_tensor_path);
  std::filesystem::remove(roi_tensor_path);
  std::cout << "dual-model roi tracker ok\n";
}

}  // namespace

int main() {
  CheckConfigValidation();
#ifdef NANO_ARMOR_VISION_HAS_PNP
  CheckPnpPipelineAndSelection();
#endif
  CheckMetadataGeometryColorAndFailures();
  CheckAsyncReplacementAndStaleness();
  CheckTwoSlotPipelineAndShutdown();
  CheckDirectFrameAndCompletionWakeup();
  CheckDualModelRoiTracker();
  std::cout << "vision worker: OK\n";
  return 0;
}
