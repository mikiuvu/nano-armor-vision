/**
 * @file config_json.hpp
 * @brief JSON 配置解析与加载接口（依赖 nlohmann::json）。
 */
#pragma once

#include "nano_armor_vision/armor_decode.hpp"
#ifdef NANO_ARMOR_VISION_HAS_PNP
#include "nano_armor_vision/armor_pnp.hpp"
#endif
#ifdef NANO_ARMOR_VISION_HAS_WORKER
#include "nano_armor_vision/vision_worker.hpp"
#endif

#include <nlohmann/json.hpp>
#include <string>

namespace nano_armor_vision {

/** @brief 解析解码选项（my_color 必填；score_threshold/nms_threshold 可选）。 */
ArmorDecodeOptions parseDecodeOptions(const nlohmann::json& node);

#ifdef NANO_ARMOR_VISION_HAS_PNP
/**
 * @brief 解析并校验显式相机标定与外参配置节点。
 * @throw std::invalid_argument 字段缺失、类型或长度不符、整数溢出或几何校验失败。
 */
ArmorCalibrationConfig parseCalibrationConfig(const nlohmann::json& node);
#endif

#ifdef NANO_ARMOR_VISION_HAS_WORKER
/**
 * @brief 解析并校验 NPU 视觉工作器配置节点。
 * @note my_color 必须显式给出；启用 PnP 构建时默认校验标定字段，除非显式 "enable_pnp": false。
 * @throw std::invalid_argument 字段缺失、类型或长度不符或校验失败。
 */
VisionConfig parseVisionConfig(const nlohmann::json& node);

/**
 * @brief 从本地 JSON 文件读取并解析 VisionConfig。
 * @throw std::runtime_error 文件无法打开或 JSON 语法错误；std::invalid_argument 配置非法。
 */
VisionConfig loadVisionConfigFile(const std::string& path);
#endif

}  // namespace nano_armor_vision
