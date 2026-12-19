/**
 * @file config_json.cpp
 * @brief config_json.hpp 的实现：严格解析并校验相机标定与工作器 JSON 配置。
 */
#include "nano_armor_vision/config_json.hpp"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace nano_armor_vision {
namespace {

std::string fieldError(const std::string& field, const std::string& message) {
  return "vision." + field + " " + message;
}

double requireNumber(const nlohmann::json& node, const char* field) {
  if (!node.contains(field) || !node.at(field).is_number())
    throw std::invalid_argument(fieldError(field, "must be a number"));
  const double value = node.at(field).get<double>();
  if (!std::isfinite(value))
    throw std::invalid_argument(fieldError(field, "must be finite"));
  return value;
}

int toStrictInt32(const nlohmann::json& value, const char* field) {
  if (!value.is_number_integer())
    throw std::invalid_argument(fieldError(field, "must be an integer"));
  int64_t converted = 0;
  if (value.is_number_unsigned()) {
    const auto raw = value.get<uint64_t>();
    if (raw > static_cast<uint64_t>(std::numeric_limits<int>::max()))
      throw std::invalid_argument(fieldError(field, "must fit a 32-bit signed integer"));
    converted = static_cast<int64_t>(raw);
  } else {
    converted = value.get<int64_t>();
  }
  if (converted < std::numeric_limits<int>::min() ||
      converted > std::numeric_limits<int>::max())
    throw std::invalid_argument(fieldError(field, "must fit a 32-bit signed integer"));
  return static_cast<int>(converted);
}

int requireInteger(const nlohmann::json& node, const char* field) {
  if (!node.contains(field))
    throw std::invalid_argument(fieldError(field, "must be an integer"));
  return toStrictInt32(node.at(field), field);
}

#if defined(NANO_ARMOR_VISION_HAS_PNP) || defined(NANO_ARMOR_VISION_HAS_WORKER)
std::string requireString(const nlohmann::json& node, const char* field) {
  if (!node.contains(field) || !node.at(field).is_string())
    throw std::invalid_argument(fieldError(field, "must be a string"));
  return node.at(field).get<std::string>();
}
#endif

#ifdef NANO_ARMOR_VISION_HAS_PNP
const nlohmann::json& requireArray(const nlohmann::json& node, const char* field,
                                   std::size_t length) {
  if (!node.contains(field) || !node.at(field).is_array())
    throw std::invalid_argument(fieldError(field, "must be an array"));
  const auto& array = node.at(field);
  if (array.size() != length)
    throw std::invalid_argument(fieldError(field, "must have the documented number of elements"));
  return array;
}
std::array<double, 5> requireDistortion(const nlohmann::json& node, const char* field) {
  const auto& array = requireArray(node, field, 5);
  std::array<double, 5> values{};
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (!array.at(index).is_number())
      throw std::invalid_argument(fieldError(field, "elements must be numbers"));
    values[index] = array.at(index).get<double>();
  }
  return values;
}

std::array<Eigen::Vector3d, 4> requireObjectPoints(const nlohmann::json& node, const char* field) {
  const auto& array = requireArray(node, field, 4);
  std::array<Eigen::Vector3d, 4> points{};
  for (std::size_t index = 0; index < points.size(); ++index) {
    const auto& entry = array.at(index);
    if (!entry.is_array() || entry.size() != 3)
      throw std::invalid_argument(fieldError(field, "entries must be three-element arrays"));
    for (std::size_t axis = 0; axis < 3; ++axis) {
      if (!entry.at(axis).is_number())
        throw std::invalid_argument(fieldError(field, "coordinates must be numbers"));
      points[index](static_cast<Eigen::Index>(axis)) = entry.at(axis).get<double>();
    }
  }
  return points;
}

Eigen::Matrix3d requireRotation(const nlohmann::json& node, const char* field) {
  const auto& array = requireArray(node, field, 3);
  Eigen::Matrix3d matrix = Eigen::Matrix3d::Zero();
  for (std::size_t row = 0; row < 3; ++row) {
    const auto& entry = array.at(row);
    if (!entry.is_array() || entry.size() != 3)
      throw std::invalid_argument(fieldError(field, "rows must be three-element arrays"));
    for (std::size_t col = 0; col < 3; ++col) {
      if (!entry.at(col).is_number())
        throw std::invalid_argument(fieldError(field, "entries must be numbers"));
      matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(col)) =
          entry.at(col).get<double>();
    }
  }
  return matrix;
}

Eigen::Vector3d requireVector(const nlohmann::json& node, const char* field) {
  const auto& array = requireArray(node, field, 3);
  Eigen::Vector3d vector = Eigen::Vector3d::Zero();
  for (std::size_t axis = 0; axis < 3; ++axis) {
    if (!array.at(axis).is_number())
      throw std::invalid_argument(fieldError(field, "coordinates must be numbers"));
    vector(static_cast<Eigen::Index>(axis)) = array.at(axis).get<double>();
  }
  return vector;
}
#endif

}  // namespace

ArmorDecodeOptions parseDecodeOptions(const nlohmann::json& node) {
  if (!node.is_object())
    throw std::invalid_argument("decode config must be a JSON object");
  ArmorDecodeOptions options;
  if (node.contains("score_threshold"))
    options.score_threshold = static_cast<float>(requireNumber(node, "score_threshold"));
  if (node.contains("nms_threshold"))
    options.nms_threshold = static_cast<float>(requireNumber(node, "nms_threshold"));
  options.my_color = static_cast<ArmorSelfColor>(requireInteger(node, "my_color"));
  const int color = static_cast<int>(options.my_color);
  if (color != 0 && color != 1 && color != 2)
    throw std::invalid_argument("vision.my_color must be 0, 1, or 2");
  if (!std::isfinite(options.score_threshold) || options.score_threshold < 0.0f || options.score_threshold > 1.0f ||
      !std::isfinite(options.nms_threshold) || options.nms_threshold < 0.0f || options.nms_threshold > 1.0f)
    throw std::invalid_argument("vision score/nms thresholds must be finite in [0,1]");
  return options;
}

#ifdef NANO_ARMOR_VISION_HAS_PNP
ArmorCalibrationConfig parseCalibrationConfig(const nlohmann::json& node) {
  if (!node.is_object())
    throw std::invalid_argument("calibration config must be a JSON object");
  ArmorCalibrationConfig config;
  config.width = requireInteger(node, "width");
  config.height = requireInteger(node, "height");
  config.fx_px = requireNumber(node, "fx_px");
  config.fy_px = requireNumber(node, "fy_px");
  config.cx_px = requireNumber(node, "cx_px");
  config.cy_px = requireNumber(node, "cy_px");
  config.distortion = requireDistortion(node, "distortion");
  config.small_object_points_m = requireObjectPoints(node, "small_object_points_m");
  config.large_object_points_m = requireObjectPoints(node, "large_object_points_m");
  config.object_points_definition = requireString(node, "object_points_definition");
  config.camera_to_body_rotation = requireRotation(node, "camera_to_body_rotation");
  config.camera_to_body_translation_m = requireVector(node, "camera_to_body_translation_m");
  if (node.contains("allowed_class_ids")) {
    const auto& array = node.at("allowed_class_ids");
    if (!array.is_array())
      throw std::invalid_argument(fieldError("allowed_class_ids", "must be an array"));
    for (const auto& entry : array) {
      config.allowed_class_ids.push_back(toStrictInt32(entry, "allowed_class_ids"));
    }
  }
  validateCalibrationConfig(config);
  return config;
}
#endif

#ifdef NANO_ARMOR_VISION_HAS_WORKER
VisionConfig parseVisionConfig(const nlohmann::json& node) {
  if (!node.is_object())
    throw std::invalid_argument("vision config must be a JSON object");
  VisionConfig config;
  config.model_path = requireString(node, "model_path");
  if (node.contains("library_path")) config.library_path = requireString(node, "library_path");
  config.width = requireInteger(node, "width");
  config.height = requireInteger(node, "height");
  if (node.contains("pipeline_slots"))
    config.pipeline_slots = requireInteger(node, "pipeline_slots");
  if (node.contains("defer_decode_until_next_forward")) {
    const auto& value = node.at("defer_decode_until_next_forward");
    if (!value.is_boolean())
      throw std::invalid_argument(
          fieldError("defer_decode_until_next_forward", "must be a boolean"));
    config.defer_decode_until_next_forward = value.get<bool>();
  }
  if (node.contains("score_threshold"))
    config.decode.score_threshold = static_cast<float>(requireNumber(node, "score_threshold"));
  if (node.contains("nms_threshold"))
    config.decode.nms_threshold = static_cast<float>(requireNumber(node, "nms_threshold"));
  config.decode.my_color = static_cast<ArmorSelfColor>(requireInteger(node, "my_color"));

  if (node.contains("roi_tracker")) {
    const auto& roi_node = node.at("roi_tracker");
    if (!roi_node.is_object())
      throw std::invalid_argument(fieldError("roi_tracker", "must be a JSON object"));
    if (roi_node.contains("enabled")) {
      const auto& val = roi_node.at("enabled");
      if (!val.is_boolean())
        throw std::invalid_argument(fieldError("roi_tracker.enabled", "must be a boolean"));
      config.roi_tracker.enabled = val.get<bool>();
    }
    if (roi_node.contains("model_path"))
      config.roi_tracker.model_path = requireString(roi_node, "model_path");
    if (roi_node.contains("expand_scale"))
      config.roi_tracker.expand_scale =
          static_cast<float>(requireNumber(roi_node, "expand_scale"));
    if (roi_node.contains("min_size_px"))
      config.roi_tracker.min_size_px = requireInteger(roi_node, "min_size_px");
    if (roi_node.contains("max_size_px"))
      config.roi_tracker.max_size_px = requireInteger(roi_node, "max_size_px");
    if (roi_node.contains("max_misses"))
      config.roi_tracker.max_misses = requireInteger(roi_node, "max_misses");
    if (roi_node.contains("full_refresh_frames"))
      config.roi_tracker.full_refresh_frames = requireInteger(roi_node, "full_refresh_frames");
    if (roi_node.contains("max_reproj_error_px"))
      config.roi_tracker.max_reproj_error_px = requireNumber(roi_node, "max_reproj_error_px");
    if (roi_node.contains("velocity_gain"))
      config.roi_tracker.velocity_gain = requireNumber(roi_node, "velocity_gain");
    if (roi_node.contains("max_predict_shift_px"))
      config.roi_tracker.max_predict_shift_px = requireNumber(roi_node, "max_predict_shift_px");
  }

  bool want_pnp = true;
  if (node.contains("enable_pnp")) {
    const auto& value = node.at("enable_pnp");
    if (!value.is_boolean())
      throw std::invalid_argument(fieldError("enable_pnp", "must be a boolean"));
    want_pnp = value.get<bool>();
  }
#ifdef NANO_ARMOR_VISION_HAS_PNP
  config.enable_pnp = want_pnp;
  if (config.enable_pnp) {
    config.calibration = parseCalibrationConfig(node);
  }
#else
  if (want_pnp && node.contains("enable_pnp")) {
    throw std::invalid_argument("vision.enable_pnp=true requires NANO_ARMOR_VISION_WITH_PNP");
  }
#endif
  validateVisionConfig(config);
  return config;
}

VisionConfig loadVisionConfigFile(const std::string& path) {
  std::ifstream stream(path);
  if (!stream)
    throw std::runtime_error("cannot open vision config file: " + path);
  nlohmann::json parsed;
  try {
    stream >> parsed;
  } catch (const nlohmann::json::exception& error) {
    throw std::runtime_error(std::string("invalid JSON in ") + path + ": " + error.what());
  }
  return parseVisionConfig(parsed);
}
#endif

}  // namespace nano_armor_vision
