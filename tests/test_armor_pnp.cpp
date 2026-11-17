/**
 * @file test_armor_pnp.cpp
 * @brief 四角 PnP 入口的合成标定测试：由 OpenCV projectPoints 生成像素，检查 solveArmorCorners
 *        的位姿复原、对象原点、顺序对应与拒绝条件。
 */
#include "nano_armor_vision/armor_pnp.hpp"
#include "nano_armor_vision/armor_decode.hpp"

#include <opencv2/calib3d.hpp>

#include <array>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

namespace {

using namespace nano_armor_vision;

const std::array<Eigen::Vector3d, 4> kPlate{
    Eigen::Vector3d(-0.090, 0.055, 0.0), Eigen::Vector3d(-0.075, -0.055, 0.0),
    Eigen::Vector3d(0.075, -0.055, 0.0), Eigen::Vector3d(0.090, 0.055, 0.0)};

constexpr double kFx = 520.0, kFy = 515.0, kCx = 319.5, kCy = 239.5;
constexpr double kRollRad = 8.0 * CV_PI / 180.0;
constexpr double kPitchRad = -12.0 * CV_PI / 180.0;
constexpr double kYawRad = 17.0 * CV_PI / 180.0;
const Eigen::Vector3d kTrueOriginM{0.031, -0.024, 0.76};
const std::array<double, 5> kZeroDistortion{0.0, 0.0, 0.0, 0.0, 0.0};
const std::array<double, 5> kDistortion{-0.275, 0.115, 0.0013, -0.0008, -0.021};

cv::Matx33d cameraMatrix() {
  return cv::Matx33d(kFx, 0, kCx, 0, kFy, kCy, 0, 0, 1);
}

cv::Vec3d rotationVector() {
  const cv::Matx33d roll(1, 0, 0, 0, std::cos(kRollRad), -std::sin(kRollRad), 0,
                         std::sin(kRollRad), std::cos(kRollRad));
  const cv::Matx33d pitch(std::cos(kPitchRad), 0, std::sin(kPitchRad), 0, 1, 0,
                          -std::sin(kPitchRad), 0, std::cos(kPitchRad));
  const cv::Matx33d yaw(std::cos(kYawRad), -std::sin(kYawRad), 0, std::sin(kYawRad),
                        std::cos(kYawRad), 0, 0, 0, 1);
  cv::Vec3d rotation;
  cv::Rodrigues(yaw * pitch * roll, rotation);
  return rotation;
}

std::array<Eigen::Vector2d, 4> projectPlate(const std::array<Eigen::Vector3d, 4>& object_points,
                                            const cv::Vec3d& rotation,
                                            const cv::Vec3d& translation,
                                            const std::array<double, 5>& distortion) {
  std::vector<cv::Point3d> object;
  for (const auto& point : object_points) object.emplace_back(point.x(), point.y(), point.z());
  std::vector<cv::Point2d> image;
  const cv::Matx<double, 1, 5> coefficients(distortion[0], distortion[1], distortion[2],
                                            distortion[3], distortion[4]);
  cv::projectPoints(object, rotation, translation, cameraMatrix(), coefficients, image);
  std::array<Eigen::Vector2d, 4> pixels;
  for (std::size_t i = 0; i < 4; ++i) pixels[i] = Eigen::Vector2d(image[i].x, image[i].y);
  return pixels;
}

ArmorCornerPnpConfig configFor(const std::array<Eigen::Vector3d, 4>& object_points,
                               const std::array<double, 5>& distortion) {
  ArmorCornerPnpConfig config;
  config.camera.width = 640;
  config.camera.height = 480;
  config.camera.fx_px = kFx;
  config.camera.fy_px = kFy;
  config.camera.cx_px = kCx;
  config.camera.cy_px = kCy;
  config.camera.distortion = distortion;
  config.object_points_m = object_points;
  return config;
}

void expectRejected(const char* name, const std::array<Eigen::Vector2d, 4>& pixels,
                    const ArmorCornerPnpConfig& config) {
  const ArmorCornerPnpResult result = solveArmorCorners(pixels, config);
  if (result.valid || std::isfinite(result.reprojection_error_px) ||
      !result.position_camera_m.isZero(0.0)) {
    std::cerr << "expected rejection: " << name << " valid=" << result.valid
              << " rms=" << result.reprojection_error_px << std::endl;
    std::exit(1);
  }
}

void expectNoValidSolution(const char* name, const std::array<Eigen::Vector2d, 4>& pixels,
                           const ArmorCornerPnpConfig& config) {
  const ArmorCornerPnpResult result = solveArmorCorners(pixels, config);
  if (result.valid) {
    std::cerr << "expected no valid solution: " << name
              << " rms=" << result.reprojection_error_px << std::endl;
    std::exit(1);
  }
}

void checkUndistortedRecovery() {
  const cv::Vec3d rotation = rotationVector();
  const cv::Vec3d translation(kTrueOriginM.x(), kTrueOriginM.y(), kTrueOriginM.z());
  const auto pixels = projectPlate(kPlate, rotation, translation, kZeroDistortion);
  const auto result = solveArmorCorners(pixels, configFor(kPlate, kZeroDistortion));
  assert(result.valid);
  assert((result.position_camera_m - kTrueOriginM).norm() < 1e-6);
  assert(result.reprojection_error_px < 1e-6);
  for (std::size_t i = 0; i < 4; ++i) {
    assert(result.corners[i].x() == pixels[i].x() && result.corners[i].y() == pixels[i].y());
  }
}

void checkDistortedRecovery() {
  const cv::Vec3d rotation = rotationVector();
  const cv::Vec3d translation(kTrueOriginM.x(), kTrueOriginM.y(), kTrueOriginM.z());
  const auto pixels = projectPlate(kPlate, rotation, translation, kDistortion);
  const auto matched = solveArmorCorners(pixels, configFor(kPlate, kDistortion));
  assert(matched.valid);
  const double matched_error = (matched.position_camera_m - kTrueOriginM).norm();
  assert(matched_error < 5e-3);
  const auto mismatched = solveArmorCorners(pixels, configFor(kPlate, kZeroDistortion));
  const double mismatched_error = (mismatched.position_camera_m - kTrueOriginM).norm();
  assert(!mismatched.valid || mismatched_error > matched_error);
}

void checkObjectFrameOrigin() {
  const cv::Vec3d rotation = rotationVector();
  const cv::Vec3d translation(kTrueOriginM.x(), kTrueOriginM.y(), kTrueOriginM.z());
  const auto pixels = projectPlate(kPlate, rotation, translation, kZeroDistortion);
  const auto centered = solveArmorCorners(pixels, configFor(kPlate, kZeroDistortion));
  assert(centered.valid && (centered.position_camera_m - kTrueOriginM).norm() < 1e-6);
  const Eigen::Vector3d offset(0.04, -0.03, 0.0);
  std::array<Eigen::Vector3d, 4> shifted;
  for (std::size_t i = 0; i < 4; ++i) shifted[i] = kPlate[i] + offset;
  const auto result = solveArmorCorners(pixels, configFor(shifted, kZeroDistortion));
  assert(result.valid);
  cv::Matx33d rotation_matrix;
  cv::Rodrigues(rotation, rotation_matrix);
  const cv::Vec3d rotated = rotation_matrix * cv::Vec3d(offset.x(), offset.y(), offset.z());
  const Eigen::Vector3d expected(translation[0] - rotated[0], translation[1] - rotated[1],
                                 translation[2] - rotated[2]);
  assert((result.position_camera_m - expected).norm() < 1e-6);
}

void checkDepthScaling() {
  const cv::Vec3d rotation = rotationVector();
  const auto near_pixels = projectPlate(kPlate, rotation, cv::Vec3d(0, 0, 0.45), kZeroDistortion);
  const auto far_pixels = projectPlate(kPlate, rotation, cv::Vec3d(0, 0, 0.90), kZeroDistortion);
  const auto near_result = solveArmorCorners(near_pixels, configFor(kPlate, kZeroDistortion));
  const auto far_result = solveArmorCorners(far_pixels, configFor(kPlate, kZeroDistortion));
  assert(near_result.valid && far_result.valid);
  assert(std::abs(near_result.position_camera_m.z() - 0.45) < 1e-6);
  assert(std::abs(far_result.position_camera_m.z() - 0.90) < 1e-6);
  std::array<Eigen::Vector3d, 4> doubled;
  for (std::size_t i = 0; i < 4; ++i) doubled[i] = 2.0 * kPlate[i];
  const auto doubled_result = solveArmorCorners(near_pixels, configFor(doubled, kZeroDistortion));
  assert(doubled_result.valid);
  assert((doubled_result.position_camera_m - Eigen::Vector3d(0.0, 0.0, 0.90)).norm() < 1e-6);
  assert(doubled_result.reprojection_error_px < 1e-6);
}

void checkModelOrderMapping() {
  const cv::Vec3d rotation = rotationVector();
  const cv::Vec3d translation(kTrueOriginM.x(), kTrueOriginM.y(), kTrueOriginM.z());
  const std::array<Eigen::Vector3d, 4> model_order{kPlate[1], kPlate[0], kPlate[3], kPlate[2]};
  const auto model_pixels = projectPlate(model_order, rotation, translation, kZeroDistortion);
  const std::array<int, 4>& order = kArmorToProjectCornerOrder;
  std::array<Eigen::Vector3d, 4> project_order_points;
  std::array<Eigen::Vector2d, 4> project_order_pixels;
  for (std::size_t i = 0; i < 4; ++i) {
    project_order_points[i] = model_order[order[i]];
    project_order_pixels[i] = model_pixels[order[i]];
  }
  for (std::size_t i = 0; i < 4; ++i) assert((project_order_points[i] - kPlate[i]).norm() == 0.0);
  const auto result =
      solveArmorCorners(project_order_pixels, configFor(project_order_points, kZeroDistortion));
  assert(result.valid);
  assert((result.position_camera_m - kTrueOriginM).norm() < 1e-6);
  const auto mismatched =
      solveArmorCorners(model_pixels, configFor(project_order_points, kZeroDistortion));
  assert(!mismatched.valid || mismatched.reprojection_error_px > 1.0);
}

void checkRejections() {
  const cv::Vec3d rotation = rotationVector();
  const cv::Vec3d translation(kTrueOriginM.x(), kTrueOriginM.y(), kTrueOriginM.z());
  const auto pixels = projectPlate(kPlate, rotation, translation, kZeroDistortion);
  const auto config = configFor(kPlate, kZeroDistortion);

  ArmorCornerPnpConfig missing;
  missing.camera = config.camera;
  expectRejected("missing_geometry", pixels, missing);

  auto zero_focal = config;
  zero_focal.camera.fx_px = 0.0;
  expectRejected("zero_focal", pixels, zero_focal);
  auto nan_focal = config;
  nan_focal.camera.fy_px = std::nan("");
  expectRejected("nan_focal", pixels, nan_focal);
  auto nan_distortion = config;
  nan_distortion.camera.distortion[2] = std::nan("");
  expectRejected("nan_distortion", pixels, nan_distortion);
  auto nan_pixel = pixels;
  nan_pixel[1].y() = std::nan("");
  expectRejected("nan_pixel", nan_pixel, config);

  const std::array<Eigen::Vector3d, 4> collinear{
      Eigen::Vector3d(-0.10, 0.0, 0.0), Eigen::Vector3d(-0.03, 0.0, 0.0),
      Eigen::Vector3d(0.03, 0.0, 0.0), Eigen::Vector3d(0.10, 0.0, 0.0)};
  expectRejected("collinear_object_points", pixels, configFor(collinear, kZeroDistortion));

  auto nonplanar = kPlate;
  nonplanar[2].z() = 1e-8;
  expectRejected("beyond_plane_tolerance", pixels, configFor(nonplanar, kZeroDistortion));

  auto within_plane = kPlate;
  for (auto& point : within_plane) point.z() = 1e-12;
  const auto tolerated = solveArmorCorners(pixels, configFor(within_plane, kZeroDistortion));
  assert(tolerated.valid && (tolerated.position_camera_m - kTrueOriginM).norm() < 1e-6);

  auto self_cross = pixels;
  std::swap(self_cross[1], self_cross[2]);
  expectRejected("self_cross_pixels", self_cross, config);

  auto displaced = pixels;
  displaced[0].x() += 25.0;
  expectNoValidSolution("displaced_pixel", displaced, config);
}

}  // namespace

int main() {
  std::cout.precision(12);
  checkUndistortedRecovery();
  checkDistortedRecovery();
  checkObjectFrameOrigin();
  checkDepthScaling();
  checkModelOrderMapping();
  checkRejections();
  std::cout << "armor pnp: OK\n";
  return 0;
}
