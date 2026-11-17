/*
 * Four-corner IPPE PnP solver adapted from chenjunnn/rm_auto_aim, commit
 * f244d0e296327d73171311ec50bf5f88856077b1 (armor_detector/src/pnp_solver.cpp),
 * with multi-solution positive-depth / minimum-RMS selection and explicit
 * geometric calibration validation.
 *
 * MIT License
 *
 * Copyright (c) 2022 ChenJun
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
#include "nano_armor_vision/armor_pnp.hpp"

#include <Eigen/Geometry>
#include <opencv2/calib3d.hpp>

#include <algorithm>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <vector>

namespace nano_armor_vision {
namespace {

constexpr double kMaxReprojectionErrorPx = 3.0;
constexpr double kObjectPlaneToleranceM = 1e-9;
constexpr double kRotationTolerance = 1e-6;

bool convexQuadrilateral(const std::array<Eigen::Vector2d, 4>& points) {
  double scale = 0.0;
  for (int i = 0; i < 4; ++i) {
    scale = std::max(scale, (points[(i + 1) % 4] - points[i]).norm());
  }
  const double tolerance = 1e-9 * scale * scale;
  bool positive = false;
  for (int i = 0; i < 4; ++i) {
    const Eigen::Vector2d first = points[(i + 1) % 4] - points[i];
    const Eigen::Vector2d second = points[(i + 2) % 4] - points[(i + 1) % 4];
    const double turn = first.x() * second.y() - first.y() * second.x();
    if (!std::isfinite(turn) || std::abs(turn) <= tolerance) return false;
    if (i == 0) {
      positive = turn > 0.0;
    } else if ((turn > 0.0) != positive) {
      return false;
    }
  }
  return true;
}

bool validCornerPnpConfig(const ArmorCornerPnpConfig& config) {
  const CameraIntrinsics& camera = config.camera;
  if (!std::isfinite(camera.fx_px) || !std::isfinite(camera.fy_px) ||
      !std::isfinite(camera.cx_px) || !std::isfinite(camera.cy_px) ||
      !(camera.fx_px > 0.0) || !(camera.fy_px > 0.0)) {
    return false;
  }
  for (double coefficient : camera.distortion) {
    if (!std::isfinite(coefficient)) return false;
  }
  return true;
}

bool validPlanarConvexObjectPoints(const std::array<Eigen::Vector3d, 4>& points) {
  std::array<Eigen::Vector2d, 4> planar;
  for (std::size_t i = 0; i < 4; ++i) {
    if (!points[i].allFinite() || std::abs(points[i].z()) > kObjectPlaneToleranceM) return false;
    planar[i] = points[i].head<2>();
  }
  return convexQuadrilateral(planar);
}

bool validCornerPnpPixels(const std::array<Eigen::Vector2d, 4>& pixels) {
  for (const auto& pixel : pixels) {
    if (!pixel.allFinite()) return false;
  }
  return convexQuadrilateral(pixels);
}

ArmorCornerPnpResult solveIppeMinimumRms(const std::array<Eigen::Vector3d, 4>& object_points_m,
                                         const std::array<Eigen::Vector2d, 4>& pixels_px,
                                         const cv::Matx33d& intrinsics,
                                         cv::InputArray distortion) {
  ArmorCornerPnpResult result;
  alignas(cv::Point3d) std::array<cv::Point3d, 4> model_storage;
  alignas(cv::Point2d) std::array<cv::Point2d, 4> pixel_storage;
  for (std::size_t k = 0; k < 4; ++k) {
    model_storage[k] =
        cv::Point3d(object_points_m[k].x(), object_points_m[k].y(), object_points_m[k].z());
    pixel_storage[k] = cv::Point2d(pixels_px[k].x(), pixels_px[k].y());
  }
  const cv::Mat model(4, 1, CV_64FC3, model_storage.data());
  const cv::Mat pixels(4, 1, CV_64FC2, pixel_storage.data());
  std::vector<cv::Mat> rotations;
  std::vector<cv::Mat> translations;
  cv::solvePnPGeneric(model, pixels, intrinsics, distortion, rotations, translations, false,
                      cv::SOLVEPNP_IPPE);
  for (std::size_t i = 0; i < translations.size(); ++i) {
    if (!cv::checkRange(translations[i]) || !cv::checkRange(rotations[i])) continue;
    const cv::Vec3d t = translations[i];
    cv::Matx33d rotation;
    cv::Rodrigues(rotations[i], rotation);
    bool in_front = t[2] > 0;
    for (const auto& point : model_storage) {
      const cv::Vec3d transformed = rotation * cv::Vec3d(point.x, point.y, point.z) + t;
      in_front = in_front && transformed[2] > 0;
    }
    if (!in_front) continue;
    alignas(cv::Point2d) std::array<cv::Point2d, 4> projected_storage;
    cv::Mat projected(4, 1, CV_64FC2, projected_storage.data());
    cv::projectPoints(model, rotations[i], translations[i], intrinsics, distortion, projected);
    double squared_error = 0.0;
    for (std::size_t k = 0; k < pixel_storage.size(); ++k) {
      const auto difference =
          projected.at<cv::Point2d>(static_cast<int>(k)) - pixel_storage[k];
      squared_error += difference.dot(difference);
    }
    const double error = std::sqrt(squared_error / pixel_storage.size());
    if (!std::isfinite(error) || error >= result.reprojection_error_px) continue;
    result.reprojection_error_px = error;
    result.position_camera_m = Eigen::Vector3d(t[0], t[1], t[2]);
    for (std::size_t k = 0; k < pixel_storage.size(); ++k) {
      result.corners[k] = Eigen::Vector2d(pixel_storage[k].x, pixel_storage[k].y);
    }
  }
  result.valid = result.position_camera_m.allFinite() && result.position_camera_m.z() > 0 &&
                 result.reprojection_error_px <= kMaxReprojectionErrorPx;
  return result;
}

}  // namespace

ArmorCornerPnpResult solveArmorCorners(const std::array<Eigen::Vector2d, 4>& pixels_px,
                                       const ArmorCornerPnpConfig& config) {
  if (!validCornerPnpConfig(config) || !validPlanarConvexObjectPoints(config.object_points_m) ||
      !validCornerPnpPixels(pixels_px)) {
    return {};
  }
  try {
    const cv::Matx33d intrinsics(config.camera.fx_px, 0, config.camera.cx_px, 0,
                                 config.camera.fy_px, config.camera.cy_px, 0, 0, 1);
    const cv::Matx<double, 1, 5> distortion(
        config.camera.distortion[0], config.camera.distortion[1], config.camera.distortion[2],
        config.camera.distortion[3], config.camera.distortion[4]);
    return solveIppeMinimumRms(config.object_points_m, pixels_px, intrinsics, distortion);
  } catch (const cv::Exception&) {
    return {};
  } catch (const std::exception&) {
    return {};
  }
}

void validateCalibrationConfig(const ArmorCalibrationConfig& config) {
  if (config.width <= 0 || config.height <= 0)
    throw std::invalid_argument("calibration width/height must be positive");
  if (!std::isfinite(config.fx_px) || !std::isfinite(config.fy_px) ||
      !std::isfinite(config.cx_px) || !std::isfinite(config.cy_px))
    throw std::invalid_argument("calibration intrinsics must be finite");
  if (!(config.fx_px > 0.0) || !(config.fy_px > 0.0))
    throw std::invalid_argument("calibration focal lengths must be positive");
  for (double coefficient : config.distortion)
    if (!std::isfinite(coefficient))
      throw std::invalid_argument("calibration distortion must be finite");
  if (!validPlanarConvexObjectPoints(config.small_object_points_m))
    throw std::invalid_argument(
        "calibration small_object_points_m must be finite planar convex object points");
  if (!validPlanarConvexObjectPoints(config.large_object_points_m))
    throw std::invalid_argument(
        "calibration large_object_points_m must be finite planar convex object points");
  if (config.object_points_definition.empty())
    throw std::invalid_argument(
        "calibration object_points_definition must describe the physical reference point");
  const Eigen::Matrix3d& rotation = config.camera_to_body_rotation;
  if (!rotation.allFinite())
    throw std::invalid_argument("calibration camera_to_body_rotation must be finite");
  // 先确认残差有限，防止大数矩阵乘法溢出绕过正交性校验。
  const double orthogonality =
      (rotation.transpose() * rotation - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff();
  if (!std::isfinite(orthogonality) || orthogonality > kRotationTolerance)
    throw std::invalid_argument("calibration camera_to_body_rotation must be orthogonal");
  const double determinant = rotation.determinant();
  if (!std::isfinite(determinant) || std::abs(determinant - 1.0) > kRotationTolerance)
    throw std::invalid_argument("calibration camera_to_body_rotation determinant must be +1");
  if (!config.camera_to_body_translation_m.allFinite())
    throw std::invalid_argument("calibration camera_to_body_translation_m must be finite");
  for (int class_id : config.allowed_class_ids)
    if (class_id < 0 || class_id >= kArmorClassCount)
      throw std::invalid_argument("calibration allowed_class_ids contains an unknown class");
}

bool cameraIntrinsicsMatchCalibration(const CameraIntrinsics& camera,
                                      const ArmorCalibrationConfig& calibration) {
  return camera.width == calibration.width && camera.height == calibration.height &&
         camera.fx_px == calibration.fx_px && camera.fy_px == calibration.fy_px &&
         camera.cx_px == calibration.cx_px && camera.cy_px == calibration.cy_px &&
         camera.distortion == calibration.distortion;
}

ArmorPose selectArmorPose(const std::vector<ArmorDetection>& detections,
                          const ArmorCalibrationConfig& config) {
  std::vector<const ArmorDetection*> ordered;
  ordered.reserve(detections.size());
  for (const auto& detection : detections) ordered.push_back(&detection);
  std::stable_sort(ordered.begin(), ordered.end(),
                   [](const auto* lhs, const auto* rhs) { return lhs->score > rhs->score; });
  ArmorPose result;
  for (const auto* detection : ordered) {
    if (!config.allowed_class_ids.empty() &&
        std::find(config.allowed_class_ids.begin(), config.allowed_class_ids.end(),
                  detection->class_id) == config.allowed_class_ids.end()) {
      continue;
    }
    const auto& object_points =
        detection->size == 1 ? config.large_object_points_m : config.small_object_points_m;
    const auto corners = armorPlateCornersInProjectOrder(*detection);
    std::array<Eigen::Vector2d, 4> pixels;
    for (int index = 0; index < 4; ++index)
      pixels[index] = Eigen::Vector2d(corners[index].x, corners[index].y);
    ArmorCornerPnpConfig pnp_config;
    pnp_config.camera.width = config.width;
    pnp_config.camera.height = config.height;
    pnp_config.camera.fx_px = config.fx_px;
    pnp_config.camera.fy_px = config.fy_px;
    pnp_config.camera.cx_px = config.cx_px;
    pnp_config.camera.cy_px = config.cy_px;
    pnp_config.camera.distortion = config.distortion;
    pnp_config.object_points_m = object_points;
    const auto pnp = solveArmorCorners(pixels, pnp_config);
    if (!pnp.valid) continue;
    result.pnp_valid = true;
    result.selected_class_id = detection->class_id;
    result.selected_color_id = detection->color_id;
    result.selected_size = detection->size;
    result.selected_score = detection->score;
    result.pnp = pnp;
    result.position_body_m =
        config.camera_to_body_rotation * pnp.position_camera_m + config.camera_to_body_translation_m;
    return result;
  }
  return result;
}

}  // namespace nano_armor_vision
