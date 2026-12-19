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
#include <Eigen/LU>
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
constexpr double kDistortionZeroEps = 1e-15;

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

bool hasNonZeroDistortion(const std::array<double, 5>& distortion) {
  for (double coeff : distortion) {
    if (std::abs(coeff) > kDistortionZeroEps) return true;
  }
  return false;
}

// 2D Newton-Raphson 反解 Brown-Conrady 径向与切向畸变，将像素坐标还原到归一化平面。
bool undistortNormalizedPoint(double xd, double yd, const std::array<double, 5>& distortion,
                              bool use_distortion, Eigen::Vector2d& out) {
  if (!use_distortion) {
    out = Eigen::Vector2d(xd, yd);
    return true;
  }
  const double k1 = distortion[0];
  const double k2 = distortion[1];
  const double p1 = distortion[2];
  const double p2 = distortion[3];
  const double k3 = distortion[4];
  double x = xd;
  double y = yd;
  for (int iter = 0; iter < 15; ++iter) {
    const double x2 = x * x;
    const double y2 = y * y;
    const double xy = x * y;
    const double r2 = x2 + y2;
    const double r4 = r2 * r2;
    const double r6 = r4 * r2;
    const double radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
    const double dradial_dr2 = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4;
    const double fx = x * radial + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x2) - xd;
    const double fy = y * radial + p1 * (r2 + 2.0 * y2) + 2.0 * p2 * xy - yd;
    if (fx * fx + fy * fy < 1e-26) {
      out = Eigen::Vector2d(x, y);
      return out.allFinite();
    }
    const double j00 = radial + 2.0 * x2 * dradial_dr2 + 2.0 * p1 * y + 6.0 * p2 * x;
    const double j01 = 2.0 * xy * dradial_dr2 + 2.0 * p1 * x + 2.0 * p2 * y;
    const double j10 = j01;
    const double j11 = radial + 2.0 * y2 * dradial_dr2 + 6.0 * p1 * y + 2.0 * p2 * x;
    const double det = j00 * j11 - j01 * j10;
    if (!std::isfinite(det) || std::abs(det) < 1e-12) return false;
    const double dx = (j11 * fx - j01 * fy) / det;
    const double dy = (-j10 * fx + j00 * fy) / det;
    x -= dx;
    y -= dy;
    if (!std::isfinite(x) || !std::isfinite(y)) return false;
    if (dx * dx + dy * dy < 1e-26) break;
  }
  const double r2 = x * x + y * y;
  const double r4 = r2 * r2;
  const double radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r4 * r2;
  const double rx = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x) - xd;
  const double ry = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y - yd;
  if (!std::isfinite(rx) || !std::isfinite(ry) || rx * rx + ry * ry > 1e-16) return false;
  out = Eigen::Vector2d(x, y);
  return true;
}

// 给定候选旋转，通过 3×3 闭式正规方程求归一化平面上的最优平移。
bool solveTranslationGivenRotation(const std::array<Eigen::Vector2d, 4>& centered_obj,
                                   const std::array<Eigen::Vector2d, 4>& norm_pts,
                                   const Eigen::Matrix3d& rotation, Eigen::Vector3d& translation) {
  double sum_x = 0.0;
  double sum_y = 0.0;
  double sum_r2 = 0.0;
  double rhs_x = 0.0;
  double rhs_y = 0.0;
  double rhs_z = 0.0;
  for (std::size_t i = 0; i < 4; ++i) {
    const double ox = centered_obj[i].x();
    const double oy = centered_obj[i].y();
    const double px = rotation(0, 0) * ox + rotation(0, 1) * oy;
    const double py = rotation(1, 0) * ox + rotation(1, 1) * oy;
    const double pz = rotation(2, 0) * ox + rotation(2, 1) * oy;
    const double xn = norm_pts[i].x();
    const double yn = norm_pts[i].y();
    const double bx = xn * pz - px;
    const double by = yn * pz - py;
    sum_x += xn;
    sum_y += yn;
    sum_r2 += xn * xn + yn * yn;
    rhs_x += bx;
    rhs_y += by;
    rhs_z -= xn * bx + yn * by;
  }
  const double denom = 4.0 * sum_r2 - sum_x * sum_x - sum_y * sum_y;
  if (!std::isfinite(denom) || !(denom > 1e-12)) return false;
  const double tz = (4.0 * rhs_z + sum_x * rhs_x + sum_y * rhs_y) / denom;
  const double tx = (rhs_x + sum_x * tz) * 0.25;
  const double ty = (rhs_y + sum_y * tz) * 0.25;
  translation = Eigen::Vector3d(tx, ty, tz);
  return translation.allFinite();
}

// 解析平面四点 IPPE（Collins & Bartoli 2014）：中心化单应 + 2×2 雅可比 SVD 双解 + 闭式平移。
bool solveIppeAnalytical(const std::array<Eigen::Vector3d, 4>& object_points_m,
                         const std::array<Eigen::Vector2d, 4>& pixels_px,
                         const CameraIntrinsics& camera, ArmorCornerPnpResult& out) {
  const bool use_distortion = hasNonZeroDistortion(camera.distortion);
  std::array<Eigen::Vector2d, 4> norm_pts;
  for (std::size_t i = 0; i < 4; ++i) {
    const double xd = (pixels_px[i].x() - camera.cx_px) / camera.fx_px;
    const double yd = (pixels_px[i].y() - camera.cy_px) / camera.fy_px;
    if (!undistortNormalizedPoint(xd, yd, camera.distortion, use_distortion, norm_pts[i])) {
      return false;
    }
  }

  Eigen::Vector2d centroid = Eigen::Vector2d::Zero();
  for (std::size_t i = 0; i < 4; ++i) centroid += object_points_m[i].head<2>();
  centroid *= 0.25;

  std::array<Eigen::Vector2d, 4> centered_obj;
  double rms_sq = 0.0;
  for (std::size_t i = 0; i < 4; ++i) {
    centered_obj[i] = object_points_m[i].head<2>() - centroid;
    rms_sq += centered_obj[i].squaredNorm();
  }
  const double obj_scale = std::sqrt(rms_sq * 0.25);
  if (!std::isfinite(obj_scale) || !(obj_scale > 1e-12)) return false;

  // 求解以 H(2,2) = 1 归一化的 4 点平面单应。
  Eigen::Matrix<double, 8, 8> linear_a = Eigen::Matrix<double, 8, 8>::Zero();
  Eigen::Matrix<double, 8, 1> linear_b;
  for (std::size_t i = 0; i < 4; ++i) {
    const double u = centered_obj[i].x() / obj_scale;
    const double v = centered_obj[i].y() / obj_scale;
    const double x = norm_pts[i].x();
    const double y = norm_pts[i].y();
    const int r0 = static_cast<int>(i * 2);
    const int r1 = r0 + 1;
    linear_a(r0, 0) = u;
    linear_a(r0, 1) = v;
    linear_a(r0, 2) = 1.0;
    linear_a(r0, 6) = -u * x;
    linear_a(r0, 7) = -v * x;
    linear_b(r0) = x;

    linear_a(r1, 3) = u;
    linear_a(r1, 4) = v;
    linear_a(r1, 5) = 1.0;
    linear_a(r1, 6) = -u * y;
    linear_a(r1, 7) = -v * y;
    linear_b(r1) = y;
  }
  const Eigen::FullPivLU<Eigen::Matrix<double, 8, 8>> lu(linear_a);
  if (!lu.isInvertible()) return false;
  const Eigen::Matrix<double, 8, 1> h = lu.solve(linear_b);
  if (!h.allFinite()) return false;

  const double vx = h(2);
  const double vy = h(5);
  Eigen::Matrix2d jac;
  jac(0, 0) = h(0) - h(6) * vx;
  jac(0, 1) = h(1) - h(7) * vx;
  jac(1, 0) = h(3) - h(6) * vy;
  jac(1, 1) = h(4) - h(7) * vy;
  if (!jac.allFinite()) return false;

  // 构造把中心射线旋转到光轴 (0,0,1) 的最短弧旋转矩阵 R_v。
  const double ray_norm = std::sqrt(vx * vx + vy * vy + 1.0);
  const double nx = vx / ray_norm;
  const double ny = vy / ray_norm;
  const double nz = 1.0 / ray_norm;
  const double inv_one_plus_nz = 1.0 / (1.0 + nz);
  Eigen::Matrix3d rv;
  rv << 1.0 - nx * nx * inv_one_plus_nz, -nx * ny * inv_one_plus_nz, -nx,
        -nx * ny * inv_one_plus_nz, 1.0 - ny * ny * inv_one_plus_nz, -ny,
        nx, ny, nz;

  Eigen::Matrix<double, 2, 3> proj_m;
  proj_m << 1.0, 0.0, -vx,
            0.0, 1.0, -vy;
  const Eigen::Matrix2d a_mat = (proj_m * rv.transpose()).leftCols<2>();
  const double det_a = a_mat.determinant();
  if (!std::isfinite(det_a) || std::abs(det_a) < 1e-12) return false;
  const Eigen::Matrix2d b_mat = a_mat.inverse() * jac;
  if (!b_mat.allFinite()) return false;

  // 2×2 矩阵的解析 SO(2) SVD：U、V 均为纯旋转，sigma2 带 det(B) 符号。
  const double e = 0.5 * (b_mat(0, 0) + b_mat(1, 1));
  const double f = 0.5 * (b_mat(0, 0) - b_mat(1, 1));
  const double g = 0.5 * (b_mat(1, 0) + b_mat(0, 1));
  const double h_skew = 0.5 * (b_mat(1, 0) - b_mat(0, 1));
  const double q_norm = std::hypot(e, h_skew);
  const double r_norm = std::hypot(f, g);
  const double sigma1 = q_norm + r_norm;
  const double sigma2 = q_norm - r_norm;
  if (!std::isfinite(sigma1) || !(sigma1 > 1e-12)) return false;
  const double a1 = std::atan2(g, f);
  const double a2 = std::atan2(h_skew, e);
  const double phi = 0.5 * (a1 + a2);
  const double theta = 0.5 * (a1 - a2);
  const double cp = std::cos(phi);
  const double sp = std::sin(phi);
  const double ct = std::cos(theta);
  const double st = std::sin(theta);
  const double ratio = std::clamp(sigma2 / sigma1, -1.0, 1.0);
  const double sin_tilt = std::sqrt(std::max(0.0, 1.0 - ratio * ratio));

  Eigen::Matrix3d u3 = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d vt3 = Eigen::Matrix3d::Identity();
  u3(0, 0) = cp;
  u3(0, 1) = -sp;
  u3(1, 0) = sp;
  u3(1, 1) = cp;
  vt3(0, 0) = ct;
  vt3(0, 1) = st;
  vt3(1, 0) = -st;
  vt3(1, 1) = ct;

  ArmorCornerPnpResult best;
  const double k1 = camera.distortion[0];
  const double k2 = camera.distortion[1];
  const double p1 = camera.distortion[2];
  const double p2 = camera.distortion[3];
  const double k3 = camera.distortion[4];
  const Eigen::Vector3d centroid3(centroid.x(), centroid.y(), 0.0);

  for (int sign : {1, -1}) {
    Eigen::Matrix3d mid = Eigen::Matrix3d::Identity();
    mid(1, 1) = ratio;
    mid(1, 2) = -sign * sin_tilt;
    mid(2, 1) = sign * sin_tilt;
    mid(2, 2) = ratio;
    Eigen::Matrix3d rotation = rv.transpose() * (u3 * mid * vt3);
    Eigen::Vector3d translation_centered;
    if (!solveTranslationGivenRotation(centered_obj, norm_pts, rotation, translation_centered)) {
      continue;
    }
    if (translation_centered.z() <= 0.0) continue;
    const Eigen::Vector3d translation = translation_centered - rotation * centroid3;
    if (!translation.allFinite() || !(translation.z() > 0.0)) continue;

    bool in_front = true;
    double squared_error = 0.0;
    for (std::size_t k = 0; k < 4; ++k) {
      const Eigen::Vector3d q = rotation * object_points_m[k] + translation;
      if (!q.allFinite() || !(q.z() > 0.0)) {
        in_front = false;
        break;
      }
      const double x = q.x() / q.z();
      const double y = q.y() / q.z();
      double xd = x;
      double yd = y;
      if (use_distortion) {
        const double r2 = x * x + y * y;
        const double r4 = r2 * r2;
        const double radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r4 * r2;
        xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
        yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
      }
      const double du = camera.fx_px * xd + camera.cx_px - pixels_px[k].x();
      const double dv = camera.fy_px * yd + camera.cy_px - pixels_px[k].y();
      squared_error += du * du + dv * dv;
    }
    if (!in_front) continue;
    const double error = std::sqrt(squared_error * 0.25);
    if (!std::isfinite(error) || error >= best.reprojection_error_px) continue;
    best.reprojection_error_px = error;
    best.position_camera_m = translation;
    best.corners = pixels_px;
  }

  best.valid = best.position_camera_m.allFinite() && best.position_camera_m.z() > 0.0 &&
               best.reprojection_error_px <= kMaxReprojectionErrorPx;
  out = best;
  return true;
}

ArmorCornerPnpResult solveIppeOpenCvFallback(const std::array<Eigen::Vector3d, 4>& object_points_m,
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
  ArmorCornerPnpResult analytical;
  if (solveIppeAnalytical(config.object_points_m, pixels_px, config.camera, analytical)) {
    return analytical;
  }
  try {
    const cv::Matx33d intrinsics(config.camera.fx_px, 0, config.camera.cx_px, 0,
                                 config.camera.fy_px, config.camera.cy_px, 0, 0, 1);
    const cv::Matx<double, 1, 5> distortion(
        config.camera.distortion[0], config.camera.distortion[1], config.camera.distortion[2],
        config.camera.distortion[3], config.camera.distortion[4]);
    return solveIppeOpenCvFallback(config.object_points_m, pixels_px, intrinsics, distortion);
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
