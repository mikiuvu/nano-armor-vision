/**
 * @file ppm.hpp
 * @brief P6 PPM 图像视图与严格读取接口；仅依赖 C++17 标准库。
 */
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace nano_armor_vision {

/** @brief P6 图像；rgb 为按行 RGB 三通道字节，可选帧身份来自头注释（timestamp_us 与外部请求时钟一致）。 */
struct PpmImage {
  int width{0};
  int height{0};
  std::vector<uint8_t> rgb;
  uint64_t timestamp_us{0};
  uint64_t frame_seq{0};
};

/**
 * @brief 严格读取 P6 PPM 文件（最大通道值固定为 255，尺寸范围 1..4096）。
 * @note 255 后仅消费单一分隔符（单个空白字符或一组 CRLF），不会吞并作为首像素的 0x0A/0x20 等字节。
 * @param path PPM 文件路径。
 * @return 解析成功返回图像，失败返回 std::nullopt。
 */
std::optional<PpmImage> readPpm(const std::string& path);

}  // namespace nano_armor_vision
