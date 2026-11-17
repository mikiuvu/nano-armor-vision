/**
 * @file armor_pnp.hpp
 * @brief 四角点 IPPE PnP 求解、显式相机标定/外参校验与最优候选姿态选择。
 * @note 本模块不提供默认标定：分辨率、内参、畸变、大小装甲板对象点、外参与物理参考点定义均须
 *       显式给出。
 */
#pragma once

#include "nano_armor_vision/armor_decode.hpp"

#include <Eigen/Core>

#include <array>
#include <limits>
#include <string>
#include <vector>

namespace nano_armor_vision {

/** @brief 相机像素尺寸、内参与 Brown-Conrady 5 参数畸变系数 (k1,k2,p1,p2,k3)。 */
struct CameraIntrinsics {
  int width{0};
  int height{0};
  double fx_px{0.0};
  double fy_px{0.0};
  double cx_px{0.0};
  double cy_px{0.0};
  std::array<double, 5> distortion{0.0, 0.0, 0.0, 0.0, 0.0};
};

/** @brief 四角 PnP 的相机参数与平面对象点（单位 m，z=0）。 */
struct ArmorCornerPnpConfig {
  CameraIntrinsics camera;
  std::array<Eigen::Vector3d, 4> object_points_m{
      Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
      Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
};

/** @brief 四角 PnP 解算结果；position_camera_m 为相机系（右、下、前）坐标，单位 m。 */
struct ArmorCornerPnpResult {
  bool valid{false};
  Eigen::Vector3d position_camera_m{Eigen::Vector3d::Zero()};
  double reprojection_error_px{std::numeric_limits<double>::infinity()};
  std::array<Eigen::Vector2d, 4> corners{
      Eigen::Vector2d::Zero(), Eigen::Vector2d::Zero(),
      Eigen::Vector2d::Zero(), Eigen::Vector2d::Zero()};
};

/**
 * @brief 由四个原图像素点与对应平面对象点求 IPPE PnP。
 * @param pixels_px 四个原图像素点，顺序与 config.object_points_m 一一对应。
 * @param config 相机内参、畸变与对象点；头文件不暴露 OpenCV 类型。
 * @return 正深度且重投影 RMS <= 3 px 时返回 valid=true；输入非法或无有效解时返回 valid=false。
 */
ArmorCornerPnpResult solveArmorCorners(const std::array<Eigen::Vector2d, 4>& pixels_px,
                                       const ArmorCornerPnpConfig& config);

/** @brief NPU 装甲检测 PnP 与外参转换所需的显式相机标定配置。 */
struct ArmorCalibrationConfig {
  int width{0};
  int height{0};
  double fx_px{0.0};
  double fy_px{0.0};
  double cx_px{0.0};
  double cy_px{0.0};
  std::array<double, 5> distortion{0.0, 0.0, 0.0, 0.0, 0.0};
  std::array<Eigen::Vector3d, 4> small_object_points_m{
      Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
      Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
  std::array<Eigen::Vector3d, 4> large_object_points_m{
      Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
      Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
  std::string object_points_definition;
  Eigen::Matrix3d camera_to_body_rotation{Eigen::Matrix3d::Zero()};
  Eigen::Vector3d camera_to_body_translation_m{Eigen::Vector3d::Zero()};
  std::vector<int> allowed_class_ids;
};

/**
 * @brief 校验显式相机标定与外参配置。
 * @throw std::invalid_argument 尺寸非正、内参/畸变非有限或焦距非正、对象点非有限/非共面/非凸、
 *        物理点定义为空、旋转矩阵非正交或行列式不为 +1、平移非有限、或 allowed_class_ids 越界。
 */
void validateCalibrationConfig(const ArmorCalibrationConfig& config);

/** @brief 相机标定几何一致性检查（用于每帧核对外部相机配置）。 */
bool cameraIntrinsicsMatchCalibration(const CameraIntrinsics& camera,
                                      const ArmorCalibrationConfig& calibration);

/** @brief 单帧 NPU 检测映射到项目点序 PnP 及机体系位置的结果。 */
struct ArmorPose {
  bool pnp_valid{false};
  int selected_class_id{-1};
  int selected_color_id{-1};
  int selected_size{-1};
  double selected_score{0.0};
  ArmorCornerPnpResult pnp;
  Eigen::Vector3d position_body_m{Eigen::Vector3d::Zero()};
};

/**
 * @brief 按置信度稳定降序遍历候选，取最高分的有效 PnP。
 * @param detections 来自已验证解码输出（decodeArmorV8）的候选列表；调用方无需预先排序。
 * @param config 须先经过 validateCalibrationConfig 校验的相机内参、对象点与外参配置。
 * @return 选中候选的相机系 PnP 与机体系位置；无有效解时 pnp_valid=false。
 */
ArmorPose selectArmorPose(const std::vector<ArmorDetection>& detections,
                          const ArmorCalibrationConfig& config);

}  // namespace nano_armor_vision
