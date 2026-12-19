/**
 * @file test_armor_decode.cpp
 * @brief armor_decode 的确定性回归测试：letterbox 几何与逆变换、置信度与候选过滤、
 *        关键点还原、包围盒、NMS 与异常输入。
 * @note 期望值按上游参考公式（network_preprocess.cpp / network_postprocess.cpp）与
 *       cv::boundingRect、cv::dnn::NMSBoxes 的实测语义独立计算，不使用源码字符串断言。
 */
#include "nano_armor_vision/armor_decode.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace nano_armor_vision;

namespace {

int g_failures = 0;

#define CHECK(condition)                                                        \
  do {                                                                          \
    if (!(condition)) {                                                         \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition);           \
      ++g_failures;                                                             \
    }                                                                           \
  } while (false)

#define CHECK_NEAR(value, expected, tolerance)                                  \
  do {                                                                          \
    const double actual_value = static_cast<double>(value);                      \
    const double wanted_value = static_cast<double>(expected);                   \
    if (!(std::fabs(actual_value - wanted_value) <= (tolerance))) {              \
      std::printf("FAIL %s:%d: %s = %.6f, expected %.6f\n", __FILE__, __LINE__,   \
                  #value, actual_value, wanted_value);                          \
      ++g_failures;                                                             \
    }                                                                           \
  } while (false)

// 21 x candidates 的行主序张量，特征优先：data[feature * candidates + index]。
struct Tensor {
  int candidates{0};
  std::vector<float> data;

  explicit Tensor(int count)
      : candidates(count), data(static_cast<size_t>(21) * count, 0.0f) {}

  float &at(int feature, int index) {
    return data[static_cast<size_t>(feature) * candidates + index];
  }

  void setColors(int index, float blue, float red, float white, float purple) {
    at(0, index) = blue;
    at(1, index) = red;
    at(2, index) = white;
    at(3, index) = purple;
  }

  void setClass(int index, int class_id, float score) { at(4 + class_id, index) = score; }

  void setPoints(int index, const std::array<ArmorPoint, 4> &points) {
    for (int point = 0; point < 4; ++point) {
      at(13 + point * 2, index) = points[point].x;
      at(13 + point * 2 + 1, index) = points[point].y;
    }
  }
};

std::vector<uint8_t> zeroImage(int width, int height) {
  return std::vector<uint8_t>(static_cast<size_t>(width) * height * 3, 0);
}

// 独立期望表：由参考实现（Python 3.10 / numpy 1.26，float32(k)/float32(255) 取高 16 位）生成，
// 与 armor_decode.cpp 的运行时转换表互不共享代码，用于核对 native bf16 输入契约。
const std::array<uint16_t, 256> kBf16ExpectedLut{
    {0x0000u, 0x3B80u, 0x3C00u, 0x3C40u, 0x3C80u, 0x3CA0u, 0x3CC0u, 0x3CE0u,
     0x3D00u, 0x3D10u, 0x3D20u, 0x3D30u, 0x3D40u, 0x3D50u, 0x3D60u, 0x3D70u,
     0x3D80u, 0x3D88u, 0x3D90u, 0x3D98u, 0x3DA0u, 0x3DA8u, 0x3DB0u, 0x3DB8u,
     0x3DC0u, 0x3DC8u, 0x3DD0u, 0x3DD8u, 0x3DE0u, 0x3DE8u, 0x3DF0u, 0x3DF8u,
     0x3E00u, 0x3E04u, 0x3E08u, 0x3E0Cu, 0x3E10u, 0x3E14u, 0x3E18u, 0x3E1Cu,
     0x3E20u, 0x3E24u, 0x3E28u, 0x3E2Cu, 0x3E30u, 0x3E34u, 0x3E38u, 0x3E3Cu,
     0x3E40u, 0x3E44u, 0x3E48u, 0x3E4Cu, 0x3E50u, 0x3E54u, 0x3E58u, 0x3E5Cu,
     0x3E60u, 0x3E64u, 0x3E68u, 0x3E6Cu, 0x3E70u, 0x3E74u, 0x3E78u, 0x3E7Cu,
     0x3E80u, 0x3E82u, 0x3E84u, 0x3E86u, 0x3E88u, 0x3E8Au, 0x3E8Cu, 0x3E8Eu,
     0x3E90u, 0x3E92u, 0x3E94u, 0x3E96u, 0x3E98u, 0x3E9Au, 0x3E9Cu, 0x3E9Eu,
     0x3EA0u, 0x3EA2u, 0x3EA4u, 0x3EA6u, 0x3EA8u, 0x3EAAu, 0x3EACu, 0x3EAEu,
     0x3EB0u, 0x3EB2u, 0x3EB4u, 0x3EB6u, 0x3EB8u, 0x3EBAu, 0x3EBCu, 0x3EBEu,
     0x3EC0u, 0x3EC2u, 0x3EC4u, 0x3EC6u, 0x3EC8u, 0x3ECAu, 0x3ECCu, 0x3ECEu,
     0x3ED0u, 0x3ED2u, 0x3ED4u, 0x3ED6u, 0x3ED8u, 0x3EDAu, 0x3EDCu, 0x3EDEu,
     0x3EE0u, 0x3EE2u, 0x3EE4u, 0x3EE6u, 0x3EE8u, 0x3EEAu, 0x3EECu, 0x3EEEu,
     0x3EF0u, 0x3EF2u, 0x3EF4u, 0x3EF6u, 0x3EF8u, 0x3EFAu, 0x3EFCu, 0x3EFEu,
     0x3F00u, 0x3F01u, 0x3F02u, 0x3F03u, 0x3F04u, 0x3F05u, 0x3F06u, 0x3F07u,
     0x3F08u, 0x3F09u, 0x3F0Au, 0x3F0Bu, 0x3F0Cu, 0x3F0Du, 0x3F0Eu, 0x3F0Fu,
     0x3F10u, 0x3F11u, 0x3F12u, 0x3F13u, 0x3F14u, 0x3F15u, 0x3F16u, 0x3F17u,
     0x3F18u, 0x3F19u, 0x3F1Au, 0x3F1Bu, 0x3F1Cu, 0x3F1Du, 0x3F1Eu, 0x3F1Fu,
     0x3F20u, 0x3F21u, 0x3F22u, 0x3F23u, 0x3F24u, 0x3F25u, 0x3F26u, 0x3F27u,
     0x3F28u, 0x3F29u, 0x3F2Au, 0x3F2Bu, 0x3F2Cu, 0x3F2Du, 0x3F2Eu, 0x3F2Fu,
     0x3F30u, 0x3F31u, 0x3F32u, 0x3F33u, 0x3F34u, 0x3F35u, 0x3F36u, 0x3F37u,
     0x3F38u, 0x3F39u, 0x3F3Au, 0x3F3Bu, 0x3F3Cu, 0x3F3Du, 0x3F3Eu, 0x3F3Fu,
     0x3F40u, 0x3F41u, 0x3F42u, 0x3F43u, 0x3F44u, 0x3F45u, 0x3F46u, 0x3F47u,
     0x3F48u, 0x3F49u, 0x3F4Au, 0x3F4Bu, 0x3F4Cu, 0x3F4Du, 0x3F4Eu, 0x3F4Fu,
     0x3F50u, 0x3F51u, 0x3F52u, 0x3F53u, 0x3F54u, 0x3F55u, 0x3F56u, 0x3F57u,
     0x3F58u, 0x3F59u, 0x3F5Au, 0x3F5Bu, 0x3F5Cu, 0x3F5Du, 0x3F5Eu, 0x3F5Fu,
     0x3F60u, 0x3F61u, 0x3F62u, 0x3F63u, 0x3F64u, 0x3F65u, 0x3F66u, 0x3F67u,
     0x3F68u, 0x3F69u, 0x3F6Au, 0x3F6Bu, 0x3F6Cu, 0x3F6Du, 0x3F6Eu, 0x3F6Fu,
     0x3F70u, 0x3F71u, 0x3F72u, 0x3F73u, 0x3F74u, 0x3F75u, 0x3F76u, 0x3F77u,
     0x3F78u, 0x3F79u, 0x3F7Au, 0x3F7Bu, 0x3F7Cu, 0x3F7Du, 0x3F7Eu, 0x3F80u}};

// 1280x720 -> 640x480：scale 0.5，左右无 padding，上下各 60。
ArmorLetterbox letterbox1280x720(std::vector<uint8_t> *storage) {
  *storage = zeroImage(1280, 720);
  const ArmorImage image{storage->data(), 1280, 720};
  return armorLetterbox(image, 640, 480);
}

// 确定性纹理，避免大片同值像素掩盖映射错误。
std::vector<uint8_t> patternedImage(int width, int height) {
  std::vector<uint8_t> rgb(static_cast<size_t>(width) * height * 3);
  for (size_t i = 0; i < rgb.size(); ++i)
    rgb[i] = static_cast<uint8_t>((i * 37 + 11) % 256);
  return rgb;
}

// 独立参考实现：按 letterbox 公式逐像素双线性采样后写入 NCHW。
std::vector<uint8_t> referenceNchwU8(const std::vector<uint8_t> &rgb, int source_width,
                                     int source_height, const ArmorLetterbox &box) {
  const int width = box.input_width;
  const int height = box.input_height;
  std::vector<uint8_t> out(static_cast<size_t>(width) * height * 3, kArmorLetterboxFill);
  const double scale_x = static_cast<double>(source_width) / box.resized_width;
  const double scale_y = static_cast<double>(source_height) / box.resized_height;
  for (int y = 0; y < box.resized_height; ++y) {
    for (int x = 0; x < box.resized_width; ++x) {
      const double clamped_x = std::min(std::max((x + 0.5) * scale_x - 0.5, 0.0),
                                        static_cast<double>(source_width - 1));
      const double clamped_y = std::min(std::max((y + 0.5) * scale_y - 0.5, 0.0),
                                        static_cast<double>(source_height - 1));
      const int x0 = static_cast<int>(std::floor(clamped_x));
      const int y0 = static_cast<int>(std::floor(clamped_y));
      const int x1 = std::min(x0 + 1, source_width - 1);
      const int y1 = std::min(y0 + 1, source_height - 1);
      const double fx = clamped_x - x0;
      const double fy = clamped_y - y0;
      const double weights[4] = {(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy),
                                 (1.0 - fx) * fy, fx * fy};
      const size_t offsets[4] = {
          (static_cast<size_t>(y0) * source_width + x0) * 3,
          (static_cast<size_t>(y0) * source_width + x1) * 3,
          (static_cast<size_t>(y1) * source_width + x0) * 3,
          (static_cast<size_t>(y1) * source_width + x1) * 3};
      for (int channel = 0; channel < 3; ++channel) {
        double value = 0.0;
        for (int corner = 0; corner < 4; ++corner)
          value += weights[corner] * rgb[offsets[corner] + channel];
        out[(static_cast<size_t>(channel) * height + (y + box.pad_y)) * width +
            (x + box.pad_x)] =
            static_cast<uint8_t>(std::lround(std::min(std::max(value, 0.0), 255.0)));
      }
    }
  }
  return out;
}

// 快速路径与通用路径都必须与参考实现逐元素一致，且输出缓冲跨帧复用。
void checkInputEquivalence(int source_width, int source_height, int net_width,
                           int net_height) {
  const std::vector<uint8_t> rgb = patternedImage(source_width, source_height);
  const ArmorImage image{rgb.data(), source_width, source_height};
  const ArmorLetterbox box = armorLetterbox(image, net_width, net_height);
  CHECK(box.valid);
  const std::vector<uint8_t> expected =
      referenceNchwU8(rgb, source_width, source_height, box);

  std::vector<uint8_t> actual_u8;
  CHECK(writeArmorInputRgbU8(image, box, &actual_u8));
  CHECK(actual_u8.size() == expected.size());
  int mismatches = 0;
  for (size_t i = 0; i < expected.size(); ++i)
    if (actual_u8[i] != expected[i])
      ++mismatches;
  CHECK(mismatches == 0);
  if (mismatches != 0)
    std::printf("  input %dx%d -> %dx%d: %d u8 mismatches\n", source_width, source_height,
                net_width, net_height, mismatches);

  // 第二帧长度不变时不应重新分配缓冲。
  const size_t capacity = actual_u8.capacity();
  CHECK(writeArmorInputRgbU8(image, box, &actual_u8));
  CHECK(actual_u8.capacity() == capacity);

  std::vector<float> actual_float;
  CHECK(writeArmorInputRgbFloat(image, box, &actual_float));
  CHECK(actual_float.size() == expected.size());
  int float_mismatches = 0;
  for (size_t i = 0; i < expected.size(); ++i)
    if (!(std::fabs(actual_float[i] - static_cast<double>(expected[i]) / 255.0) <= 1e-6))
      ++float_mismatches;
  CHECK(float_mismatches == 0);

  // bf16 路径：期望值来自独立转换表，逐元素核对 vector 与直写两种写出方式。
  std::vector<uint16_t> expected_bf16(expected.size());
  for (size_t i = 0; i < expected.size(); ++i)
    expected_bf16[i] = kBf16ExpectedLut[expected[i]];
  std::vector<uint16_t> actual_bf16;
  CHECK(writeArmorInputRgbBf16(image, box, &actual_bf16));
  CHECK(actual_bf16.size() == expected_bf16.size());
  int bf16_mismatches = 0;
  for (size_t i = 0; i < expected_bf16.size(); ++i)
    if (actual_bf16[i] != expected_bf16[i])
      ++bf16_mismatches;
  CHECK(bf16_mismatches == 0);
  if (bf16_mismatches != 0)
    std::printf("  input %dx%d -> %dx%d: %d bf16 mismatches\n", source_width, source_height,
                net_width, net_height, bf16_mismatches);

  std::vector<uint16_t> direct_bf16(actual_bf16.size(), 0xFFFFu);
  CHECK(writeArmorInputRgbBf16To(image, box, direct_bf16.data(), direct_bf16.size()));
  CHECK(direct_bf16 == actual_bf16);

  std::vector<float> direct_float(actual_float.size(), -1.0f);
  CHECK(writeArmorInputRgbFloatTo(image, box, direct_float.data(), direct_float.size()));
  CHECK(direct_float == actual_float);

  // uint8 原始像素：vector 与直写必须逐字节一致，且不经过任何取值变换。
  std::vector<uint8_t> direct_u8(actual_u8.size(), 0xFFu);
  CHECK(writeArmorInputRgbU8To(image, box, direct_u8.data(), direct_u8.size()));
  CHECK(direct_u8 == actual_u8);

  // 容量不足时拒绝写入，不留下半帧结果。
  std::vector<uint16_t> too_small(actual_bf16.size() - 1, 0xFFFFu);
  CHECK(!writeArmorInputRgbBf16To(image, box, too_small.data(), too_small.size()));
  CHECK(!writeArmorInputRgbFloatTo(image, box, direct_float.data(), direct_float.size() - 1));
  for (const uint16_t value : too_small)
    CHECK(value == 0xFFFFu);
  std::vector<uint8_t> too_small_u8(actual_u8.size() - 1, 0xFFu);
  CHECK(!writeArmorInputRgbU8To(image, box, too_small_u8.data(), too_small_u8.size()));
  for (const uint8_t value : too_small_u8)
    CHECK(value == 0xFFu);
}

// 网络输入坐标下的四角，还原后为 (200,280)(200,400)(320,400)(320,280)。
const std::array<ArmorPoint, 4> kNetworkPoints{{{100.0f, 200.0f},
                                                {100.0f, 260.0f},
                                                {160.0f, 260.0f},
                                                {160.0f, 200.0f}}};

void testLetterboxGeometry() {
  std::vector<uint8_t> storage;
  const ArmorLetterbox box = letterbox1280x720(&storage);
  CHECK(box.valid);
  CHECK(box.origin_width == 1280 && box.origin_height == 720);
  CHECK(box.input_width == 640 && box.input_height == 480);
  CHECK(box.resized_width == 640 && box.resized_height == 360);
  CHECK(box.pad_x == 0 && box.pad_y == 60);
  CHECK_NEAR(box.scale, 0.5, 1e-6);

  // 同宽高比时整幅缩放，无 padding。
  const std::vector<uint8_t> storage_4x3 = zeroImage(1440, 1080);
  const ArmorImage image_4x3{storage_4x3.data(), 1440, 1080};
  const ArmorLetterbox full = armorLetterbox(image_4x3, 640, 480);
  CHECK(full.valid);
  CHECK(full.resized_width == 640 && full.resized_height == 480);
  CHECK(full.pad_x == 0 && full.pad_y == 0);
  CHECK_NEAR(full.scale, 4.0 / 9.0, 1e-6);

  // 反向映射：网络输入中心回到原图中心。
  float out_x = 0.0f;
  float out_y = 0.0f;
  box.toOriginal(320.0f, 240.0f, &out_x, &out_y);
  CHECK_NEAR(out_x, 640.0, 1e-4);
  CHECK_NEAR(out_y, 360.0, 1e-4);
  CHECK_NEAR(320.0, out_x * box.scale + box.pad_x, 1e-3);
  CHECK_NEAR(240.0, out_y * box.scale + box.pad_y, 1e-3);

  // 非法尺寸不产生有效变换。
  const ArmorImage empty{nullptr, 0, 0};
  CHECK(!armorLetterbox(empty, 640, 480).valid);
  const ArmorImage no_pixels{nullptr, 100, 100};
  CHECK(!armorLetterbox(no_pixels, 640, 480).valid);
}

void testInputTensorLayout() {
  const uint8_t pixels[12] = {255, 0,   0,   0,   255, 0,
                              0,   0,   255, 255, 255, 255};
  const ArmorImage image{pixels, 2, 2};
  const ArmorLetterbox box = armorLetterbox(image, 2, 2);
  CHECK(box.valid && box.pad_x == 0 && box.pad_y == 0);

  std::vector<uint8_t> nchw;
  CHECK(writeArmorInputRgbU8(image, box, &nchw));
  CHECK(nchw.size() == 12);
  const uint8_t expected[12] = {255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255};
  for (size_t i = 0; i < nchw.size(); ++i)
    CHECK(nchw[i] == expected[i]);

  std::vector<float> float_tensor;
  CHECK(writeArmorInputRgbFloat(image, box, &float_tensor));
  CHECK(float_tensor.size() == 12);
  for (size_t i = 0; i < float_tensor.size(); ++i)
    CHECK_NEAR(float_tensor[i], static_cast<double>(expected[i]) / 255.0, 1e-6);
}

void testLetterboxPaddingFill() {
  // 4x2 原图 -> 4x4 输入：上下各补 1 行 124。
  std::vector<uint8_t> pixels(4 * 2 * 3);
  for (size_t i = 0; i < pixels.size(); i += 3) {
    pixels[i] = 10;
    pixels[i + 1] = 20;
    pixels[i + 2] = 30;
  }
  const ArmorImage image{pixels.data(), 4, 2};
  const ArmorLetterbox box = armorLetterbox(image, 4, 4);
  CHECK(box.valid);
  CHECK(box.resized_width == 4 && box.resized_height == 2);
  CHECK(box.pad_x == 0 && box.pad_y == 1);

  std::vector<uint8_t> nchw;
  CHECK(writeArmorInputRgbU8(image, box, &nchw));
  CHECK(nchw.size() == 48);
  for (int channel = 0; channel < 3; ++channel) {
    const size_t plane = static_cast<size_t>(channel) * 16;
    for (int x = 0; x < 4; ++x) {
      CHECK(nchw[plane + x] == 124);
      CHECK(nchw[plane + 12 + x] == 124);
      CHECK(nchw[plane + 4 + x] == static_cast<uint8_t>(10 + channel * 10));
      CHECK(nchw[plane + 8 + x] == static_cast<uint8_t>(10 + channel * 10));
    }
  }
}

void testInputPathEquivalence() {
  // 无缩放、无 padding：板端 640x480 -> 640x480 的同形快速路径。
  checkInputEquivalence(64, 48, 64, 48);
  // 无缩放但需要上下 padding：填 124 后按行复制。
  checkInputEquivalence(64, 48, 64, 56);
  // 需要双线性缩放，无 padding：通用路径。
  checkInputEquivalence(20, 10, 16, 8);
  // 缩放并 padding。
  checkInputEquivalence(20, 10, 16, 10);
  // 居中取整后 pad 为 0，但仍有 1 像素右/下 padding：必须补 124 而不是保留旧内容。
  checkInputEquivalence(64, 48, 64, 49);
  checkInputEquivalence(48, 64, 49, 64);
}

// native bf16 输入：0..255 全部取值的转换必须与独立期望表逐位一致。
void testBf16InputLut() {
  std::vector<uint8_t> pixels(256 * 3);
  for (int value = 0; value < 256; ++value) {
    pixels[static_cast<size_t>(value) * 3] = static_cast<uint8_t>(value);
    pixels[static_cast<size_t>(value) * 3 + 1] = static_cast<uint8_t>(value);
    pixels[static_cast<size_t>(value) * 3 + 2] = static_cast<uint8_t>(value);
  }
  const ArmorImage image{pixels.data(), 256, 1};
  const ArmorLetterbox box = armorLetterbox(image, 256, 1);
  CHECK(box.valid);
  CHECK(box.resized_width == 256 && box.resized_height == 1);
  CHECK(box.pad_x == 0 && box.pad_y == 0);

  std::vector<uint16_t> tensor;
  CHECK(writeArmorInputRgbBf16(image, box, &tensor));
  CHECK(tensor.size() == 256 * 3);
  for (int channel = 0; channel < 3; ++channel)
    for (int value = 0; value < 256; ++value)
      CHECK(tensor[static_cast<size_t>(channel) * 256 + value] == kBf16ExpectedLut[value]);

  const std::array<uint16_t, 256> &lut = armorBf16InputLut();
  for (int value = 0; value < 256; ++value)
    CHECK(lut[value] == kBf16ExpectedLut[value]);
  CHECK(lut[kArmorLetterboxFill] == kBf16ExpectedLut[kArmorLetterboxFill]);
}

// BF16 direct 写出覆盖对齐边界、向量尾部、前缀/后缀哨兵和不可向量化输入。
void testBf16WriterBoundaries() {
  constexpr size_t kGuard = 32;
  const std::array<std::pair<int, int>, 11> shapes{{
      {1, 1}, {3, 1}, {7, 1}, {8, 1}, {9, 1}, {17, 1},
      {31, 1}, {33, 1}, {40, 1}, {48, 3}, {80, 5},
  }};
  for (const auto &shape : shapes) {
    const int width = shape.first;
    const int height = shape.second;
    const std::vector<uint8_t> rgb = patternedImage(width, height);
    const ArmorImage image{rgb.data(), width, height};
    const ArmorLetterbox box = armorLetterbox(image, width, height);
    CHECK(box.valid);

    const size_t plane = static_cast<size_t>(width) * height;
    const size_t required = plane * 3;
    const std::vector<uint16_t> expected = [&] {
      std::vector<uint16_t> values(required);
      for (size_t y = 0; y < static_cast<size_t>(height); ++y) {
        for (size_t x = 0; x < static_cast<size_t>(width); ++x) {
          const size_t source = (y * width + x) * 3;
          const size_t target = y * width + x;
          for (size_t channel = 0; channel < 3; ++channel)
            values[channel * plane + target] =
                kBf16ExpectedLut[rgb[source + channel]];
        }
      }
      return values;
    }();

    std::vector<uint16_t> guarded(required + 2 * kGuard + 8, 0xA55Au);
    const uintptr_t base = reinterpret_cast<uintptr_t>(guarded.data());
    const size_t align_offset =
        (16 - (base % 16)) % 16 / sizeof(uint16_t);
    uint16_t *output = guarded.data() + kGuard + align_offset;
    std::fill(output, output + required, 0xFFFFu);
    CHECK(writeArmorInputRgbBf16To(image, box, output, required));
    CHECK(std::equal(expected.begin(), expected.end(), output));
    for (const uint16_t *guard = guarded.data() + align_offset;
         guard != output; ++guard)
      CHECK(*guard == 0xA55Au);
    for (const uint16_t *guard = output + required;
         guard != guarded.data() + guarded.size(); ++guard)
      CHECK(*guard == 0xA55Au);
  }

  {
    const std::vector<uint8_t> rgb = patternedImage(40, 1);
    std::vector<uint8_t> source(rgb.size() + 1);
    std::copy(rgb.begin(), rgb.end(), source.begin() + 1);
    const ArmorImage image{source.data() + 1, 40, 1};
    const ArmorLetterbox box = armorLetterbox(image, 40, 1);
    std::vector<uint16_t> expected(120);
    for (size_t x = 0; x < 40; ++x) {
      for (size_t channel = 0; channel < 3; ++channel)
        expected[channel * 40 + x] = kBf16ExpectedLut[rgb[x * 3 + channel]];
    }
    std::vector<uint16_t> storage(120 + 2 * kGuard + 8, 0xA55Au);
    uint16_t *aligned = storage.data() + kGuard;
    while ((reinterpret_cast<uintptr_t>(aligned) % 16) != 0)
      ++aligned;
    uint16_t *unaligned = aligned + 1;
    CHECK(writeArmorInputRgbBf16To(image, box, unaligned, 120));
    CHECK(std::equal(expected.begin(), expected.end(), unaligned));
    for (const uint16_t *guard = storage.data(); guard != unaligned; ++guard)
      CHECK(*guard == 0xA55Au);
    for (const uint16_t *guard = unaligned + 120;
         guard != storage.data() + storage.size(); ++guard)
      CHECK(*guard == 0xA55Au);
  }
}

// uint8 原始输入：0..255 全部取值必须原样写出，既不除 255 也不套 bf16 转换表。
void testU8RawPassthrough() {
  std::vector<uint8_t> pixels(256 * 3);
  for (int value = 0; value < 256; ++value) {
    for (int channel = 0; channel < 3; ++channel) {
      pixels[static_cast<size_t>(value) * 3 + static_cast<size_t>(channel)] =
          static_cast<uint8_t>(value);
    }
  }
  const ArmorImage image{pixels.data(), 256, 1};
  const ArmorLetterbox box = armorLetterbox(image, 256, 1);
  CHECK(box.valid);
  CHECK(box.resized_width == 256 && box.resized_height == 1);
  CHECK(box.pad_x == 0 && box.pad_y == 0);

  std::vector<uint8_t> tensor;
  CHECK(writeArmorInputRgbU8(image, box, &tensor));
  CHECK(tensor.size() == 256 * 3);
  int mismatches = 0;
  for (int channel = 0; channel < 3; ++channel) {
    for (int value = 0; value < 256; ++value) {
      if (tensor[static_cast<size_t>(channel) * 256 + static_cast<size_t>(value)] !=
          static_cast<uint8_t>(value)) {
        ++mismatches;
      }
    }
  }
  CHECK(mismatches == 0);
  if (mismatches != 0)
    std::printf("  u8 passthrough: %d mismatches\n", mismatches);

  std::vector<uint8_t> direct(256 * 3, 0);
  CHECK(writeArmorInputRgbU8To(image, box, direct.data(), direct.size()));
  CHECK(direct == tensor);
}

// uint8 写出契约边界：空指针、容量差 1、非法变换与空图像都必须拒绝，且不写入半帧。
void testU8WriterBoundaries() {
  const std::vector<uint8_t> rgb = patternedImage(8, 4);
  const ArmorImage image{rgb.data(), 8, 4};
  const ArmorLetterbox box = armorLetterbox(image, 8, 4);
  CHECK(box.valid);
  const size_t required = 8u * 4u * 3u;

  std::vector<uint8_t> buffer(required, 0x5Au);
  CHECK(!writeArmorInputRgbU8To(image, box, nullptr, required));
  CHECK(!writeArmorInputRgbU8To(image, box, buffer.data(), required - 1));
  CHECK(!writeArmorInputRgbU8To(image, box, buffer.data(), 0));
  for (const uint8_t value : buffer)
    CHECK(value == 0x5Au);

  // 容量大于所需长度时只写前 required 个元素，多出的一个保持原值。
  std::vector<uint8_t> larger(required + 1, 0x5Au);
  CHECK(writeArmorInputRgbU8To(image, box, larger.data(), larger.size()));
  CHECK(larger[required] == 0x5Au);
  std::vector<uint8_t> exact;
  CHECK(writeArmorInputRgbU8(image, box, &exact));
  CHECK(exact.size() == required);
  for (size_t i = 0; i < required; ++i)
    CHECK(larger[i] == exact[i]);

  const ArmorImage no_pixels{nullptr, 8, 4};
  CHECK(!writeArmorInputRgbU8To(no_pixels, box, buffer.data(), buffer.size()));
  CHECK(!writeArmorInputRgbU8To(image, ArmorLetterbox{}, buffer.data(), buffer.size()));
  std::vector<uint8_t> vector_out;
  CHECK(!writeArmorInputRgbU8(no_pixels, box, &vector_out));
  CHECK(!writeArmorInputRgbU8(image, ArmorLetterbox{}, &vector_out));
  CHECK(!writeArmorInputRgbU8(image, box, nullptr));
}

// uint8 原始 RGB8 平面契约：名称、qscale/zero_point、pixel_format 必须同时匹配；量化张量与
// RGB/BGR packed、纯张量标记等其它布局一律拒绝。
void testUint8InputContract() {
  const int rgb_planar = kArmorUint8PixelFormatRgbPlanar;
  CHECK(rgb_planar == 2);
  CHECK(std::string(kArmorUint8InputName) == "images_raw");

  std::string error;
  CHECK(checkArmorUint8InputContract(kArmorUint8InputName, 1.0f, 0, rgb_planar, &error));

  // 非恒等量化：1/255 是量化 uint8 的典型 scale，不能按原始像素写出。
  error.clear();
  CHECK(!checkArmorUint8InputContract(kArmorUint8InputName, 1.0f / 255.0f, 0, rgb_planar, &error));
  CHECK(!error.empty());
  error.clear();
  CHECK(!checkArmorUint8InputContract(kArmorUint8InputName, 2.0f, 0, rgb_planar, &error));
  error.clear();
  CHECK(!checkArmorUint8InputContract(kArmorUint8InputName, 1.0f, -128, rgb_planar, &error));
  error.clear();
  CHECK(!checkArmorUint8InputContract(kArmorUint8InputName, 1.0f, 1, rgb_planar, &error));

  // 布局：RGB/BGR packed、BGR planar 与纯张量标记都不是原始 RGB8 平面像素。
  for (const int layout : {0, 1, 3, 100}) {
    error.clear();
    CHECK(!checkArmorUint8InputContract(kArmorUint8InputName, 1.0f, 0, layout, &error));
    CHECK(!error.empty());
  }

  // 名称：不是已知模型输入名时拒绝。
  error.clear();
  CHECK(!checkArmorUint8InputContract("images", 1.0f, 0, rgb_planar, &error));
  error.clear();
  CHECK(!checkArmorUint8InputContract("images_raw_extra", 1.0f, 0, rgb_planar, &error));
  error.clear();
  CHECK(!checkArmorUint8InputContract(nullptr, 1.0f, 0, rgb_planar, &error));
}

void testDecodeConfidenceAndRestore() {
  std::vector<uint8_t> storage;
  const ArmorLetterbox box = letterbox1280x720(&storage);
  Tensor tensor(2);
  tensor.setColors(0, 0.10f, 0.90f, 0.20f, 0.05f);
  tensor.setClass(0, 3, 0.80f);
  tensor.setPoints(0, kNetworkPoints);

  ArmorDecodeOptions options;
  options.candidates = tensor.candidates;
  options.my_color = ArmorSelfColor::kBoth;
  const ArmorDecodeResult result =
      decodeArmorV8(tensor.data.data(), options, box);
  CHECK(result.ok);
  CHECK(result.detections.size() == 1);
  if (result.detections.size() == 1) {
    const ArmorDetection &detection = result.detections.front();
    CHECK(detection.class_id == 3);
    CHECK(detection.color_id == static_cast<int>(ArmorColorId::kRed));
    CHECK(detection.size == 0);
    CHECK_NEAR(detection.score, 0.80, 1e-6);
    CHECK_NEAR(detection.points[0].x, 200.0, 1e-3);
    CHECK_NEAR(detection.points[0].y, 280.0, 1e-3);
    CHECK_NEAR(detection.points[1].x, 200.0, 1e-3);
    CHECK_NEAR(detection.points[1].y, 400.0, 1e-3);
    CHECK_NEAR(detection.points[2].x, 320.0, 1e-3);
    CHECK_NEAR(detection.points[2].y, 400.0, 1e-3);
    CHECK_NEAR(detection.points[3].x, 320.0, 1e-3);
    CHECK_NEAR(detection.points[3].y, 280.0, 1e-3);
    CHECK(detection.left == 200 && detection.top == 280);
    // floor(320)-floor(200)+1 = 121，与 cv::boundingRect 一致。
    CHECK(detection.width == 121 && detection.height == 121);
  }
}

void testArmorSizeFromClass() {
  std::vector<uint8_t> storage;
  const ArmorLetterbox box = letterbox1280x720(&storage);
  for (const int class_id : {1, 7}) {
    Tensor tensor(1);
    tensor.setColors(0, 0.10f, 0.90f, 0.20f, 0.05f);
    tensor.setClass(0, class_id, 0.70f);
    tensor.setPoints(0, kNetworkPoints);
    ArmorDecodeOptions options;
    options.candidates = tensor.candidates;
    const ArmorDecodeResult result =
        decodeArmorV8(tensor.data.data(), options, box);
    CHECK(result.detections.size() == 1);
    if (result.detections.size() == 1)
      CHECK(result.detections.front().size == 1);
  }
  // 其余类别为小装甲板。
  Tensor small(1);
  small.setColors(0, 0.10f, 0.90f, 0.20f, 0.05f);
  small.setClass(0, 0, 0.70f);
  small.setPoints(0, kNetworkPoints);
  ArmorDecodeOptions options;
  options.candidates = small.candidates;
  const ArmorDecodeResult result = decodeArmorV8(small.data.data(), options, box);
  CHECK(result.detections.size() == 1);
  if (result.detections.size() == 1)
    CHECK(result.detections.front().size == 0);
}

void testCandidateFiltering() {
  std::vector<uint8_t> storage;
  const ArmorLetterbox box = letterbox1280x720(&storage);

  // 置信度低于阈值。
  Tensor low(1);
  low.setColors(0, 0.10f, 0.90f, 0.20f, 0.05f);
  low.setClass(0, 3, 0.40f);
  low.setPoints(0, kNetworkPoints);
  ArmorDecodeOptions options;
  options.candidates = low.candidates;
  CHECK(decodeArmorV8(low.data.data(), options, box).detections.empty());

  // 紫色异常色。
  Tensor purple(1);
  purple.setColors(0, 0.10f, 0.20f, 0.30f, 0.90f);
  purple.setClass(0, 3, 0.90f);
  purple.setPoints(0, kNetworkPoints);
  options.candidates = purple.candidates;
  CHECK(decodeArmorV8(purple.data.data(), options, box).detections.empty());

  // 己方颜色：我方红丢红，我方蓝丢蓝，演示模式两者都留。
  Tensor red(1);
  red.setColors(0, 0.10f, 0.90f, 0.20f, 0.05f);
  red.setClass(0, 3, 0.90f);
  red.setPoints(0, kNetworkPoints);
  options.candidates = red.candidates;
  options.my_color = ArmorSelfColor::kRed;
  CHECK(decodeArmorV8(red.data.data(), options, box).detections.empty());
  options.my_color = ArmorSelfColor::kBlue;
  CHECK(decodeArmorV8(red.data.data(), options, box).detections.size() == 1);
  options.my_color = ArmorSelfColor::kBoth;
  CHECK(decodeArmorV8(red.data.data(), options, box).detections.size() == 1);

  Tensor blue(1);
  blue.setColors(0, 0.90f, 0.10f, 0.20f, 0.05f);
  blue.setClass(0, 3, 0.90f);
  blue.setPoints(0, kNetworkPoints);
  options.candidates = blue.candidates;
  options.my_color = ArmorSelfColor::kBlue;
  CHECK(decodeArmorV8(blue.data.data(), options, box).detections.empty());
}

void testNms() {
  std::vector<uint8_t> storage;
  const ArmorLetterbox box = letterbox1280x720(&storage);
  const std::array<ArmorPoint, 4> far_points{{{400.0f, 200.0f},
                                              {400.0f, 260.0f},
                                              {460.0f, 260.0f},
                                              {460.0f, 200.0f}}};
  Tensor tensor(2);
  tensor.setColors(0, 0.10f, 0.90f, 0.20f, 0.05f);
  tensor.setClass(0, 3, 0.90f);
  tensor.setPoints(0, kNetworkPoints);
  tensor.setColors(1, 0.10f, 0.90f, 0.20f, 0.05f);
  tensor.setClass(1, 3, 0.80f);
  tensor.setPoints(1, kNetworkPoints);
  ArmorDecodeOptions options;
  options.candidates = tensor.candidates;
  // 完全重合：IoU = 1.0，默认阈值 0.2 抑制低分框。
  CHECK(decodeArmorV8(tensor.data.data(), options, box).detections.size() == 1);
  // 阈值 1.0 时 IoU 不严格大于阈值，两框都保留。
  options.nms_threshold = 1.0f;
  CHECK(decodeArmorV8(tensor.data.data(), options, box).detections.size() == 2);

  // 不相交：IoU = 0，默认阈值下两框都保留。
  Tensor disjoint(2);
  disjoint.setColors(0, 0.10f, 0.90f, 0.20f, 0.05f);
  disjoint.setClass(0, 3, 0.90f);
  disjoint.setPoints(0, kNetworkPoints);
  disjoint.setColors(1, 0.10f, 0.90f, 0.20f, 0.05f);
  disjoint.setClass(1, 3, 0.80f);
  disjoint.setPoints(1, far_points);
  ArmorDecodeOptions disjoint_options;
  disjoint_options.candidates = disjoint.candidates;
  CHECK(decodeArmorV8(disjoint.data.data(), disjoint_options, box).detections.size() == 2);
}

void testNonFiniteInput() {
  std::vector<uint8_t> storage;
  const ArmorLetterbox box = letterbox1280x720(&storage);
  const float nan = std::numeric_limits<float>::quiet_NaN();

  Tensor nan_class(1);
  nan_class.setColors(0, 0.10f, 0.90f, 0.20f, 0.05f);
  nan_class.at(4, 0) = nan;
  nan_class.setPoints(0, kNetworkPoints);
  ArmorDecodeOptions options;
  options.candidates = nan_class.candidates;
  CHECK(decodeArmorV8(nan_class.data.data(), options, box).detections.empty());

  Tensor nan_point(1);
  nan_point.setColors(0, 0.10f, 0.90f, 0.20f, 0.05f);
  nan_point.setClass(0, 3, 0.90f);
  nan_point.setPoints(0, kNetworkPoints);
  nan_point.at(13, 0) = nan;
  CHECK(decodeArmorV8(nan_point.data.data(), options, box).detections.empty());

  // 关键点还原后超出原图范围，按上游语义丢弃。
  Tensor outside(1);
  outside.setColors(0, 0.10f, 0.90f, 0.20f, 0.05f);
  outside.setClass(0, 3, 0.90f);
  outside.setPoints(0, {{{100.0f, 2000.0f}, {100.0f, 260.0f}, {160.0f, 260.0f},
                         {160.0f, 200.0f}}});
  CHECK(decodeArmorV8(outside.data.data(), options, box).detections.empty());
}

void testAbnormalArguments() {
  std::vector<uint8_t> storage;
  const ArmorLetterbox box = letterbox1280x720(&storage);
  Tensor tensor(1);
  tensor.setColors(0, 0.10f, 0.90f, 0.20f, 0.05f);
  tensor.setClass(0, 3, 0.90f);
  tensor.setPoints(0, kNetworkPoints);

  ArmorDecodeOptions options;
  options.candidates = tensor.candidates;
  CHECK(!decodeArmorV8(nullptr, options, box).ok);
  CHECK(decodeArmorV8(tensor.data.data(), options, box).error.empty());

  ArmorDecodeOptions low_features = options;
  low_features.features = 20;
  CHECK(!decodeArmorV8(tensor.data.data(), low_features, box).ok);

  // 仅支持 v8-21；25 等其他布局必须被拒绝，避免契约误解。
  ArmorDecodeOptions high_features = options;
  high_features.features = 25;
  CHECK(!decodeArmorV8(tensor.data.data(), high_features, box).ok);

  ArmorDecodeOptions no_candidates = options;
  no_candidates.candidates = 0;
  CHECK(!decodeArmorV8(tensor.data.data(), no_candidates, box).ok);

  CHECK(!decodeArmorV8(tensor.data.data(), options, ArmorLetterbox{}).ok);

  ArmorDecodeOptions nan_threshold = options;
  nan_threshold.score_threshold = std::numeric_limits<float>::quiet_NaN();
  CHECK(!decodeArmorV8(tensor.data.data(), nan_threshold, box).ok);

  // 阈值必须落在 [0,1]。
  ArmorDecodeOptions high_score = options;
  high_score.score_threshold = 1.5f;
  CHECK(!decodeArmorV8(tensor.data.data(), high_score, box).ok);
  ArmorDecodeOptions negative_score = options;
  negative_score.score_threshold = -0.1f;
  CHECK(!decodeArmorV8(tensor.data.data(), negative_score, box).ok);
  ArmorDecodeOptions high_nms = options;
  high_nms.nms_threshold = 1.5f;
  CHECK(!decodeArmorV8(tensor.data.data(), high_nms, box).ok);
  ArmorDecodeOptions negative_nms = options;
  negative_nms.nms_threshold = -0.1f;
  CHECK(!decodeArmorV8(tensor.data.data(), negative_nms, box).ok);
  ArmorDecodeOptions boundary = options;
  boundary.score_threshold = 0.0f;
  boundary.nms_threshold = 1.0f;
  CHECK(decodeArmorV8(tensor.data.data(), boundary, box).ok);

  ArmorDecodeOptions short_tensor = options;
  short_tensor.tensor_length = static_cast<size_t>(options.features) *
                                   static_cast<size_t>(options.candidates) -
                               1;
  CHECK(!decodeArmorV8(tensor.data.data(), short_tensor, box).ok);

  ArmorDecodeOptions exact_tensor = options;
  exact_tensor.tensor_length = static_cast<size_t>(options.features) *
                               static_cast<size_t>(options.candidates);
  CHECK(decodeArmorV8(tensor.data.data(), exact_tensor, box).ok);
}

void testBoundingRectMatchesCv() {
  int left = 0;
  int top = 0;
  int width = 0;
  int height = 0;

  // 全部为小数：cv2.boundingRect == (9, 20, 23, 21)。
  const std::array<ArmorPoint, 4> fractional{
      {{10.2f, 20.7f}, {30.9f, 21.1f}, {31.4f, 40.2f}, {9.8f, 39.5f}}};
  armorBoundingRect(fractional, &left, &top, &width, &height);
  CHECK(left == 9 && top == 20 && width == 23 && height == 21);

  // 整数坐标（BF16 常见）：cv2.boundingRect == (10, 20, 22, 22)；max 为整数时不能少 1 像素。
  const std::array<ArmorPoint, 4> integers{
      {{10.0f, 20.0f}, {10.0f, 41.0f}, {31.0f, 41.0f}, {31.0f, 20.0f}}};
  armorBoundingRect(integers, &left, &top, &width, &height);
  CHECK(left == 10 && top == 20 && width == 22 && height == 22);

  // 混合：min 为小数、max 为整数，cv2.boundingRect == (10, 20, 22, 22)。
  const std::array<ArmorPoint, 4> mixed{
      {{10.2f, 20.7f}, {10.2f, 41.0f}, {31.0f, 41.0f}, {31.0f, 20.7f}}};
  armorBoundingRect(mixed, &left, &top, &width, &height);
  CHECK(left == 10 && top == 20 && width == 22 && height == 22);

  // 单点：cv2.boundingRect == (5, 5, 1, 1)。
  const std::array<ArmorPoint, 4> single{
      {{5.0f, 5.0f}, {5.0f, 5.0f}, {5.0f, 5.0f}, {5.0f, 5.0f}}};
  armorBoundingRect(single, &left, &top, &width, &height);
  CHECK(left == 5 && top == 5 && width == 1 && height == 1);

  // 负坐标：cv2.boundingRect == (-3, -4, 3, 3)。
  const std::array<ArmorPoint, 4> negative{
      {{-3.0f, -4.0f}, {-3.0f, -2.0f}, {-1.0f, -2.0f}, {-1.0f, -4.0f}}};
  armorBoundingRect(negative, &left, &top, &width, &height);
  CHECK(left == -3 && top == -4 && width == 3 && height == 3);
}

void testConfidenceHelperAndCornerOrder() {
  Tensor tensor(3);
  tensor.at(4 + 0, 0) = 0.10f;
  tensor.at(4 + 3, 0) = 0.80f;
  tensor.at(4 + 8, 0) = 0.20f;
  int class_id = -1;
  CHECK_NEAR(armorCandidateConfidence(tensor.data.data(), tensor.candidates, 0, &class_id),
             0.80, 1e-6);
  CHECK(class_id == 3);
  CHECK(!std::isfinite(armorCandidateConfidence(tensor.data.data(), tensor.candidates, 5,
                                                &class_id)));
  CHECK(!std::isfinite(armorCandidateConfidence(nullptr, tensor.candidates, 0, &class_id)));

  ArmorDetection detection;
  detection.points = kNetworkPoints;
  const std::array<ArmorPoint, 4> ordered =
      armorPlateCornersInProjectOrder(detection);
  CHECK(ordered[0].x == detection.points[1].x && ordered[0].y == detection.points[1].y);
  CHECK(ordered[1].x == detection.points[0].x && ordered[1].y == detection.points[0].y);
  CHECK(ordered[2].x == detection.points[3].x && ordered[2].y == detection.points[3].y);
  CHECK(ordered[3].x == detection.points[2].x && ordered[3].y == detection.points[2].y);
}

void testPlanarRgbEquivalence() {
  struct Case {
    int width;
    int height;
    int offset;
  };
  const Case cases[] = {
      {640, 480, 0},
      {640, 480, 1},
      {640, 360, 0},
      {320, 480, 0},
      {800, 600, 0},
  };
  for (const auto &c : cases) {
    const size_t plane = static_cast<size_t>(c.width) * c.height;
    std::vector<uint8_t> packed(plane * 3 + static_cast<size_t>(c.offset), 0);
    std::vector<uint8_t> planar(plane * 3 + static_cast<size_t>(c.offset), 0);
    uint8_t *packed_ptr = packed.data() + c.offset;
    uint8_t *planar_ptr = planar.data() + c.offset;
    for (size_t i = 0; i < plane; ++i) {
      const uint8_t r = static_cast<uint8_t>((i * 7 + 13) & 0xFF);
      const uint8_t g = static_cast<uint8_t>((i * 11 + 59) & 0xFF);
      const uint8_t b = static_cast<uint8_t>((i * 19 + 197) & 0xFF);
      packed_ptr[i * 3] = r;
      packed_ptr[i * 3 + 1] = g;
      packed_ptr[i * 3 + 2] = b;
      planar_ptr[i] = r;
      planar_ptr[plane + i] = g;
      planar_ptr[2 * plane + i] = b;
    }
    const ArmorImage img_packed{packed_ptr, c.width, c.height, ArmorPixelLayout::kRgbPacked};
    const ArmorImage img_planar{planar_ptr, c.width, c.height, ArmorPixelLayout::kRgbPlanar};
    const ArmorLetterbox box = armorLetterbox(img_packed, kArmorInputWidth, kArmorInputHeight);
    CHECK(box.valid);

    std::vector<uint8_t> u8_packed;
    std::vector<uint8_t> u8_planar;
    CHECK(writeArmorInputRgbU8(img_packed, box, &u8_packed));
    CHECK(writeArmorInputRgbU8(img_planar, box, &u8_planar));
    CHECK(u8_packed == u8_planar);

    std::vector<float> f32_packed;
    std::vector<float> f32_planar;
    CHECK(writeArmorInputRgbFloat(img_packed, box, &f32_packed));
    CHECK(writeArmorInputRgbFloat(img_planar, box, &f32_planar));
    CHECK(f32_packed == f32_planar);

    std::vector<uint16_t> bf16_packed;
    std::vector<uint16_t> bf16_planar;
    CHECK(writeArmorInputRgbBf16(img_packed, box, &bf16_packed));
    CHECK(writeArmorInputRgbBf16(img_planar, box, &bf16_planar));
    CHECK(bf16_packed == bf16_planar);
  }
}

void testDynamicGridAndRoiCropEquivalence() {
  CHECK(armorExpectedCandidateCount(640, 480) == 6300);
  CHECK(armorExpectedCandidateCount(256, 256) == 1344);
  CHECK(armorExpectedCandidateCount(192, 192) == 756);
  CHECK(armorExpectedCandidateCount(320, 320) == 2100);
  CHECK(armorExpectedCandidateCount(128, 128) == 336);
  CHECK(armorExpectedCandidateCount(0, 256) == 0);
  CHECK(armorExpectedCandidateCount(-32, 256) == 0);
  CHECK(armorExpectedCandidateCount(250, 256) == 0);
  CHECK(armorExpectedCandidateCount(4128, 256) == 0);

  constexpr int kFullW = 640;
  constexpr int kFullH = 480;
  constexpr size_t kFullPlane = static_cast<size_t>(kFullW) * kFullH;
  std::vector<uint8_t> full_packed(kFullPlane * 3 + 3, 0);
  std::vector<uint8_t> full_planar(kFullPlane * 3 + 3, 0);
  uint8_t *packed_ptr = full_packed.data() + 1;
  uint8_t *planar_ptr = full_planar.data() + 1;
  for (int y = 0; y < kFullH; ++y) {
    for (int x = 0; x < kFullW; ++x) {
      const size_t idx = static_cast<size_t>(y) * kFullW + x;
      const uint8_t r = static_cast<uint8_t>((x * 5 + y * 3 + 17) & 0xFF);
      const uint8_t g = static_cast<uint8_t>((x * 7 + y * 11 + 41) & 0xFF);
      const uint8_t b = static_cast<uint8_t>((x * 13 + y * 19 + 89) & 0xFF);
      packed_ptr[idx * 3] = r;
      packed_ptr[idx * 3 + 1] = g;
      packed_ptr[idx * 3 + 2] = b;
      planar_ptr[idx] = r;
      planar_ptr[kFullPlane + idx] = g;
      planar_ptr[2 * kFullPlane + idx] = b;
    }
  }

  struct RoiCase {
    ArmorRoiRect roi;
    int in_w;
    int in_h;
  };
  const RoiCase cases[] = {
      {{197, 113, 256, 256}, 256, 256},  // 1:1 非对齐原点直裁
      {{0, 0, 256, 256}, 256, 256},      // 左上边界
      {{384, 224, 256, 256}, 256, 256},  // 右下边界
      {{120, 60, 360, 360}, 256, 256},   // 下采样双线性
      {{210, 140, 200, 120}, 192, 192},  // 非正方形带灰边填充
      {{300, 200, 140, 140}, 192, 192},  // 上采样双线性
  };

  for (const auto &c : cases) {
    // 构造手工裁剪的参考小图。
    const size_t crop_plane = static_cast<size_t>(c.roi.width) * c.roi.height;
    std::vector<uint8_t> manual_packed(crop_plane * 3, 0);
    for (int y = 0; y < c.roi.height; ++y) {
      for (int x = 0; x < c.roi.width; ++x) {
        const size_t src = (static_cast<size_t>(c.roi.y + y) * kFullW + (c.roi.x + x)) * 3;
        const size_t dst = (static_cast<size_t>(y) * c.roi.width + x) * 3;
        manual_packed[dst] = packed_ptr[src];
        manual_packed[dst + 1] = packed_ptr[src + 1];
        manual_packed[dst + 2] = packed_ptr[src + 2];
      }
    }

    const ArmorImage img_manual{manual_packed.data(), c.roi.width, c.roi.height,
                                ArmorPixelLayout::kRgbPacked};
    const ArmorImage img_packed{packed_ptr, kFullW, kFullH, ArmorPixelLayout::kRgbPacked, c.roi};
    const ArmorImage img_planar{planar_ptr, kFullW, kFullH, ArmorPixelLayout::kRgbPlanar, c.roi};

    const ArmorLetterbox box_manual = armorLetterbox(img_manual, c.in_w, c.in_h);
    const ArmorLetterbox box_packed = armorLetterbox(img_packed, c.in_w, c.in_h);
    const ArmorLetterbox box_planar = armorLetterbox(img_planar, c.in_w, c.in_h);
    CHECK(box_manual.valid && box_packed.valid && box_planar.valid);
    CHECK(box_packed.roi_x == c.roi.x && box_packed.roi_y == c.roi.y);
    CHECK(box_packed.scale == box_manual.scale && box_packed.pad_x == box_manual.pad_x &&
          box_packed.pad_y == box_manual.pad_y);

    // 校验坐标还原直接回到整图坐标系。
    float mx = 0.0f, my = 0.0f, ox = 0.0f, oy = 0.0f;
    box_manual.toOriginal(100.0f, 90.0f, &mx, &my);
    box_packed.toOriginal(100.0f, 90.0f, &ox, &oy);
    CHECK_NEAR(ox, mx + static_cast<float>(c.roi.x), 1e-5);
    CHECK_NEAR(oy, my + static_cast<float>(c.roi.y), 1e-5);

    std::vector<uint8_t> u8_m, u8_pk, u8_pl;
    CHECK(writeArmorInputRgbU8(img_manual, box_manual, &u8_m));
    CHECK(writeArmorInputRgbU8(img_packed, box_packed, &u8_pk));
    CHECK(writeArmorInputRgbU8(img_planar, box_planar, &u8_pl));
    CHECK(u8_pk == u8_m && u8_pl == u8_m);

    std::vector<float> f32_m, f32_pk, f32_pl;
    CHECK(writeArmorInputRgbFloat(img_manual, box_manual, &f32_m));
    CHECK(writeArmorInputRgbFloat(img_packed, box_packed, &f32_pk));
    CHECK(writeArmorInputRgbFloat(img_planar, box_planar, &f32_pl));
    CHECK(f32_pk == f32_m && f32_pl == f32_m);

    std::vector<uint16_t> bf16_m, bf16_pk, bf16_pl;
    CHECK(writeArmorInputRgbBf16(img_manual, box_manual, &bf16_m));
    CHECK(writeArmorInputRgbBf16(img_packed, box_packed, &bf16_pk));
    CHECK(writeArmorInputRgbBf16(img_planar, box_planar, &bf16_pl));
    CHECK(bf16_pk == bf16_m && bf16_pl == bf16_m);
  }

  // 非法/越界 ROI 必须拒绝。
  const ArmorRoiRect bad_rois[] = {
      {-1, 0, 100, 100},
      {0, -1, 100, 100},
      {10, 0, 0, 0},
      {500, 0, 200, 200},
      {0, 400, 200, 200},
  };
  for (const auto &bad : bad_rois) {
    const ArmorImage bad_img{planar_ptr, kFullW, kFullH, ArmorPixelLayout::kRgbPlanar, bad};
    CHECK(!armorLetterbox(bad_img, 256, 256).valid);
  }
  // box 与 image.roi 不一致时写入器必须拒绝。
  const ArmorImage img_a{planar_ptr, kFullW, kFullH, ArmorPixelLayout::kRgbPlanar, {10, 20, 256, 256}};
  const ArmorImage img_b{planar_ptr, kFullW, kFullH, ArmorPixelLayout::kRgbPlanar, {12, 20, 256, 256}};
  const ArmorLetterbox box_a = armorLetterbox(img_a, 256, 256);
  std::vector<uint16_t> bf16_tmp;
  CHECK(!writeArmorInputRgbBf16(img_b, box_a, &bf16_tmp));
}

}  // namespace

int main() {
  testLetterboxGeometry();
  testInputTensorLayout();
  testLetterboxPaddingFill();
  testInputPathEquivalence();
  testBf16InputLut();
  testBf16WriterBoundaries();
  testU8RawPassthrough();
  testU8WriterBoundaries();
  testUint8InputContract();
  testDecodeConfidenceAndRestore();
  testArmorSizeFromClass();
  testCandidateFiltering();
  testNms();
  testNonFiniteInput();
  testAbnormalArguments();
  testBoundingRectMatchesCv();
  testConfidenceHelperAndCornerOrder();
  testPlanarRgbEquivalence();
  testDynamicGridAndRoiCropEquivalence();

  if (g_failures != 0) {
    std::printf("npu armor decode: %d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("npu armor decode: OK\n");
  return 0;
}
