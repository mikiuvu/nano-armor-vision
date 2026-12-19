/**
 * @file armor_decode.cpp
 * @brief armor_decode.hpp 的实现：letterbox 预处理与 v8-21 输出解码。
 */
#include "nano_armor_vision/armor_decode.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#if defined(NANO_ARMOR_VISION_C906_RVV07)
#include <riscv_vector.h>

#if __riscv_v != 7000
#error "NANO_ARMOR_VISION_C906_RVV07 requires the Xuantie RVV 0.7 toolchain"
#endif
#endif

namespace nano_armor_vision {

int armorExpectedCandidateCount(int input_width, int input_height) {
  if (input_width < 32 || input_height < 32 || input_width > 4096 || input_height > 4096 ||
      (input_width % 32) != 0 || (input_height % 32) != 0) {
    return 0;
  }
  const int64_t w8 = input_width / 8;
  const int64_t h8 = input_height / 8;
  const int64_t w16 = input_width / 16;
  const int64_t h16 = input_height / 16;
  const int64_t w32 = input_width / 32;
  const int64_t h32 = input_height / 32;
  const int64_t total = w8 * h8 + w16 * h16 + w32 * h32;
  if (total <= 0 || total > std::numeric_limits<int>::max()) {
    return 0;
  }
  return static_cast<int>(total);
}

const std::array<const char *, kArmorClassCount> kArmorClassNames{
    "哨兵", "英雄", "工程", "3号步兵", "4号步兵", "5号步兵", "前哨站",
    "基地（底部）", "基地（顶部）"};

const std::array<const char *, kArmorColorCount> kArmorColorNames{
    "蓝色", "红色", "白色", "紫色"};

namespace {

// 解析图像的有效裁剪区域；roi 全零代表整图，任一字段非零时须完整落在原图范围内。
bool resolveArmorRoi(const ArmorImage &image, ArmorRoiRect *roi) {
  if (roi == nullptr || image.width <= 0 || image.height <= 0) {
    return false;
  }
  if (image.roi.x == 0 && image.roi.y == 0 && image.roi.width == 0 && image.roi.height == 0) {
    *roi = ArmorRoiRect{0, 0, image.width, image.height};
    return true;
  }
  if (image.roi.x < 0 || image.roi.y < 0 || image.roi.width <= 0 || image.roi.height <= 0) {
    return false;
  }
  const int64_t right = static_cast<int64_t>(image.roi.x) + static_cast<int64_t>(image.roi.width);
  const int64_t bottom = static_cast<int64_t>(image.roi.y) + static_cast<int64_t>(image.roi.height);
  if (right > static_cast<int64_t>(image.width) || bottom > static_cast<int64_t>(image.height)) {
    return false;
  }
  *roi = image.roi;
  return true;
}

bool validateImageAndBox(const ArmorImage &image, const ArmorLetterbox &box, ArmorRoiRect *roi) {
  if (image.rgb == nullptr || !box.valid || box.input_width <= 0 || box.input_height <= 0) {
    return false;
  }
  if (!resolveArmorRoi(image, roi)) {
    return false;
  }
  return roi->x == box.roi_x && roi->y == box.roi_y &&
         roi->width == box.origin_width && roi->height == box.origin_height;
}

// 双线性采样；源坐标在 ROI 局部坐标系下越界时钳制到 ROI 边缘像素，与手工裁图后缩放逐字节一致。
void sampleBilinear(const ArmorImage &image, const ArmorRoiRect &roi,
                    double x, double y, uint8_t *rgb) {
  const int max_x = roi.width - 1;
  const int max_y = roi.height - 1;
  const double clamped_x = std::min(std::max(x, 0.0), static_cast<double>(max_x));
  const double clamped_y = std::min(std::max(y, 0.0), static_cast<double>(max_y));
  const int x0 = static_cast<int>(std::floor(clamped_x));
  const int y0 = static_cast<int>(std::floor(clamped_y));
  const int x1 = std::min(x0 + 1, max_x);
  const int y1 = std::min(y0 + 1, max_y);
  const int sx0 = roi.x + x0;
  const int sx1 = roi.x + x1;
  const int sy0 = roi.y + y0;
  const int sy1 = roi.y + y1;
  const double fx = clamped_x - x0;
  const double fy = clamped_y - y0;
  const double weights[4] = {(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy),
                             (1.0 - fx) * fy, fx * fy};
  if (image.layout == ArmorPixelLayout::kRgbPlanar) {
    const size_t src_plane = static_cast<size_t>(image.width) * image.height;
    const size_t offsets[4] = {
        static_cast<size_t>(sy0) * image.width + sx0,
        static_cast<size_t>(sy0) * image.width + sx1,
        static_cast<size_t>(sy1) * image.width + sx0,
        static_cast<size_t>(sy1) * image.width + sx1};
    for (int channel = 0; channel < 3; ++channel) {
      const uint8_t *plane_ptr = image.rgb + static_cast<size_t>(channel) * src_plane;
      double value = 0.0;
      for (int corner = 0; corner < 4; ++corner)
        value += weights[corner] * plane_ptr[offsets[corner]];
      rgb[channel] = static_cast<uint8_t>(std::lround(std::min(std::max(value, 0.0), 255.0)));
    }
  } else {
    const size_t offsets[4] = {
        (static_cast<size_t>(sy0) * image.width + sx0) * 3,
        (static_cast<size_t>(sy0) * image.width + sx1) * 3,
        (static_cast<size_t>(sy1) * image.width + sx0) * 3,
        (static_cast<size_t>(sy1) * image.width + sx1) * 3};
    for (int channel = 0; channel < 3; ++channel) {
      double value = 0.0;
      for (int corner = 0; corner < 4; ++corner)
        value += weights[corner] * image.rgb[offsets[corner] + channel];
      rgb[channel] = static_cast<uint8_t>(std::lround(std::min(std::max(value, 0.0), 255.0)));
    }
  }
}

// 输出元素类型与取值映射：u8 直通，float 归一化到 0..1，bf16 走转换表。
// 上下文在每次预处理开始时取一次：转换表访问带 function-local static 的线程安全 guard，
// 放进逐元素循环会让每个分量的取表都带上 guard 检查与分支（板端 RISC-V 汇编中 guard 的慢路径
// 调用点也在循环内）。
struct U8Traits {
  using Type = uint8_t;
  struct Context {};
  static Context Prepare() { return Context{}; }
  static Type From(const Context &, uint8_t _value) { return _value; }
  static Type Fill(const Context &) { return kArmorLetterboxFill; }
};

struct FloatTraits {
  using Type = float;
  struct Context {};
  static Context Prepare() { return Context{}; }
  static Type From(const Context &, uint8_t _value) {
    return static_cast<float>(_value) / 255.0f;
  }
  static Type Fill(const Context &) {
    return static_cast<float>(kArmorLetterboxFill) / 255.0f;
  }
};

struct Bf16Traits {
  using Type = uint16_t;
  struct Context {
    const uint16_t *table{nullptr};
  };
  static Context Prepare() { return Context{armorBf16InputLut().data()}; }
  static Type From(const Context &context, uint8_t _value) { return context.table[_value]; }
  static Type Fill(const Context &context) { return context.table[kArmorLetterboxFill]; }
};

#if defined(NANO_ARMOR_VISION_C906_RVV07)
constexpr std::size_t kBf16RvvAlignment = 16;

bool Aligned16(const void *pointer) {
  return (reinterpret_cast<std::uintptr_t>(pointer) &
          (kBf16RvvAlignment - 1)) == 0;
}

// RVV 0.7 的索引 load 使用字节偏移；u8 索引先扩展到 u16，再左移一位读取
// uint16_t 转换表。
inline void StoreBf16ValuesRvv(vuint8m2_t samples, std::uint16_t *destination,
                               word_type vl, const std::uint16_t *lut) {
  const vuint16m4_t indexes = vwcvtu_x_x_v_u16m4(samples, vl);
  const vuint16m4_t byte_offsets = vsll_vx_u16m4(indexes, 1, vl);
  const vuint16m4_t converted = vloxei16_v_u16m4(lut, byte_offsets, vl);
  vse16_v_u16m4(destination, converted, vl);
}

// 一次三通道 segment load 读取 RGB，再分别经原 LUT 写入三个 NCHW 平面。
void StoreBf16RgbRvv(const std::uint8_t *source, std::uint16_t *red,
                     std::uint16_t *green, std::uint16_t *blue, int width,
                     const std::uint16_t *lut) {
  for (int x = 0; x < width;) {
    const word_type vl = vsetvl_e8m2(static_cast<word_type>(width - x));
    vuint8m2_t samples_red, samples_green, samples_blue;
    vlseg3e8_v_u8m2(&samples_red, &samples_green, &samples_blue,
                    source + static_cast<std::size_t>(x) * 3, vl);
    StoreBf16ValuesRvv(samples_red, red + x, vl, lut);
    StoreBf16ValuesRvv(samples_green, green + x, vl, lut);
    StoreBf16ValuesRvv(samples_blue, blue + x, vl, lut);
    x += static_cast<int>(vl);
  }
}

// 连续三平面 RGB 直接单流顺序读并查 LUT 写 BF16，省去三通道解交错与三路分散写。
void StoreBf16PlanarRvv(const std::uint8_t *source, std::uint16_t *destination,
                        std::size_t count, const std::uint16_t *lut) {
  for (std::size_t index = 0; index < count;) {
    const word_type vl = vsetvl_e8m2(static_cast<word_type>(count - index));
    const vuint8m2_t samples = vle8_v_u8m2(source + index, vl);
    StoreBf16ValuesRvv(samples, destination + index, vl, lut);
    index += static_cast<std::size_t>(vl);
  }
}

// 处理无缩放无填充的整图或 ROI 子图（包括 1:1 平面 ROI 裁切）。不满足对齐或需要缩放/填充时
// 返回 false，回退到通用实现。
bool writeArmorInputRgbBf16RvvUnscaled(const ArmorImage &image,
                                      const ArmorRoiRect &roi,
                                      const ArmorLetterbox &box,
                                      std::uint16_t *out) {
  if (image.rgb == nullptr || image.width <= 0 || image.height <= 0 ||
      box.resized_width != roi.width ||
      box.resized_height != roi.height ||
      box.resized_width != box.input_width ||
      box.resized_height != box.input_height || box.pad_x != 0 || box.pad_y != 0) {
    return false;
  }

  const std::size_t plane =
      static_cast<std::size_t>(box.input_width) * box.input_height;
  const std::uint16_t *lut = armorBf16InputLut().data();
  const bool full_image =
      roi.x == 0 && roi.y == 0 && roi.width == image.width && roi.height == image.height;
  if (image.layout == ArmorPixelLayout::kRgbPlanar) {
    // vle8 为单字节元素连续加载，无 16 字节地址对齐约束；仅校验 BF16 输出与查表基址对齐。
    if (!Aligned16(out) || !Aligned16(lut)) {
      return false;
    }
    if (full_image) {
      StoreBf16PlanarRvv(image.rgb, out, plane * 3, lut);
      return true;
    }
    const bool dst_rows_aligned =
        box.input_height == 1 ||
        (static_cast<std::size_t>(box.input_width) * sizeof(std::uint16_t)) %
                kBf16RvvAlignment ==
            0;
    const bool planes_aligned =
        (plane * sizeof(std::uint16_t)) % kBf16RvvAlignment == 0;
    if (!dst_rows_aligned || !planes_aligned) {
      return false;
    }
    const std::size_t src_plane = static_cast<std::size_t>(image.width) * image.height;
    for (int channel = 0; channel < 3; ++channel) {
      const std::uint8_t *src_ch = image.rgb + static_cast<std::size_t>(channel) * src_plane;
      std::uint16_t *dst_ch = out + static_cast<std::size_t>(channel) * plane;
      for (int y = 0; y < box.resized_height; ++y) {
        const std::uint8_t *src_row =
            src_ch + static_cast<std::size_t>(roi.y + y) * image.width + roi.x;
        std::uint16_t *dst_row = dst_ch + static_cast<std::size_t>(y) * box.input_width;
        StoreBf16PlanarRvv(src_row, dst_row, static_cast<std::size_t>(box.resized_width), lut);
      }
    }
    return true;
  }

  const std::uint8_t *roi_origin =
      image.rgb + (static_cast<std::size_t>(roi.y) * image.width + roi.x) * 3;
  const bool source_rows_aligned =
      box.resized_height == 1 ||
      (static_cast<std::size_t>(image.width) * 3) % kBf16RvvAlignment == 0;
  const bool destination_rows_aligned =
      box.input_height == 1 ||
      (static_cast<std::size_t>(box.input_width) * sizeof(std::uint16_t)) %
              kBf16RvvAlignment ==
          0;
  const bool planes_aligned =
      (plane * sizeof(std::uint16_t)) % kBf16RvvAlignment == 0;
  if (!source_rows_aligned || !destination_rows_aligned || !planes_aligned ||
      !Aligned16(roi_origin) || !Aligned16(out) || !Aligned16(lut)) {
    return false;
  }

  for (int y = 0; y < box.resized_height; ++y) {
    const std::uint8_t *source_row =
        roi_origin + static_cast<std::size_t>(y) * image.width * 3;
    const std::size_t target_row =
        static_cast<std::size_t>(y) * box.input_width;
    StoreBf16RgbRvv(source_row, out + target_row,
                    out + plane + target_row, out + 2 * plane + target_row,
                    box.resized_width, lut);
  }
  return true;
}
#endif

/**
 * @brief letterbox 后按 RGB NCHW 写出到调用方缓冲。
 * @note resized 尺寸等于原图尺寸时不需要插值，直接按行做 HWC→NCHW；需要 padding 时先整幅填
 *       124 再复制，其余情况走双线性通用路径。三种元素类型共用同一几何语义。
 */
template <typename Traits>
void writeLetterboxRgbTo(const ArmorImage &image, const ArmorRoiRect &roi,
                         const ArmorLetterbox &box, typename Traits::Type *out) {
  const size_t plane = static_cast<size_t>(box.input_width) * box.input_height;
  const typename Traits::Context context = Traits::Prepare();
  const bool unscaled =
      box.resized_width == roi.width && box.resized_height == roi.height;
  if (unscaled) {
    const bool full_image =
        roi.x == 0 && roi.y == 0 && roi.width == image.width && roi.height == image.height;
    const bool full_cover =
        box.resized_width == box.input_width && box.resized_height == box.input_height &&
        box.pad_x == 0 && box.pad_y == 0;
    // 复制区未覆盖整个输出时都要先填 124；居中取整后 pad 可能为 0，但右/下仍余 1 像素。
    if (box.resized_width != box.input_width || box.resized_height != box.input_height)
      std::fill(out, out + plane * 3, Traits::Fill(context));
    if (image.layout == ArmorPixelLayout::kRgbPlanar) {
      if (full_image && full_cover) {
        if constexpr (std::is_same_v<typename Traits::Type, uint8_t>) {
          std::memcpy(out, image.rgb, plane * 3);
        } else {
          const size_t total = plane * 3;
          for (size_t i = 0; i < total; ++i) out[i] = Traits::From(context, image.rgb[i]);
        }
        return;
      }
      const size_t src_plane = static_cast<size_t>(image.width) * image.height;
      for (int channel = 0; channel < 3; ++channel) {
        const uint8_t *src_ch = image.rgb + static_cast<size_t>(channel) * src_plane;
        typename Traits::Type *dst_ch = out + static_cast<size_t>(channel) * plane;
        for (int y = 0; y < box.resized_height; ++y) {
          const uint8_t *source_row =
              src_ch + static_cast<size_t>(roi.y + y) * image.width + roi.x;
          typename Traits::Type *target_row =
              dst_ch + static_cast<size_t>(y + box.pad_y) * box.input_width + box.pad_x;
          if constexpr (std::is_same_v<typename Traits::Type, uint8_t>) {
            std::memcpy(target_row, source_row, static_cast<size_t>(box.resized_width));
          } else {
            for (int x = 0; x < box.resized_width; ++x)
              target_row[x] = Traits::From(context, source_row[x]);
          }
        }
      }
      return;
    }
    for (int y = 0; y < box.resized_height; ++y) {
      const uint8_t *source_row =
          image.rgb + (static_cast<size_t>(roi.y + y) * image.width + roi.x) * 3;
      const size_t target_row =
          static_cast<size_t>(y + box.pad_y) * box.input_width + box.pad_x;
      for (int x = 0; x < box.resized_width; ++x) {
        out[target_row + x] = Traits::From(context, source_row[x * 3]);
        out[plane + target_row + x] = Traits::From(context, source_row[x * 3 + 1]);
        out[2 * plane + target_row + x] = Traits::From(context, source_row[x * 3 + 2]);
      }
    }
    return;
  }

  std::fill(out, out + plane * 3, Traits::Fill(context));
  const double scale_x = static_cast<double>(roi.width) / box.resized_width;
  const double scale_y = static_cast<double>(roi.height) / box.resized_height;
  uint8_t rgb[3];
  for (int y = 0; y < box.resized_height; ++y) {
    const size_t target_row =
        static_cast<size_t>(y + box.pad_y) * box.input_width + box.pad_x;
    for (int x = 0; x < box.resized_width; ++x) {
      sampleBilinear(image, roi, (x + 0.5) * scale_x - 0.5, (y + 0.5) * scale_y - 0.5, rgb);
      out[target_row + x] = Traits::From(context, rgb[0]);
      out[plane + target_row + x] = Traits::From(context, rgb[1]);
      out[2 * plane + target_row + x] = Traits::From(context, rgb[2]);
    }
  }
}

/**
 * @brief letterbox 后按 RGB NCHW 写出到可复用 vector。
 * @note 只在长度变化时扩容，稳态下每帧不重新分配。
 */
template <typename Traits>
bool writeLetterboxRgb(const ArmorImage &image, const ArmorRoiRect &roi,
                       const ArmorLetterbox &box, std::vector<typename Traits::Type> *out) {
  const size_t plane = static_cast<size_t>(box.input_width) * box.input_height;
  if (out->size() != plane * 3)
    out->resize(plane * 3);
  writeLetterboxRgbTo<Traits>(image, roi, box, out->data());
  return true;
}

// 以整数矩形计算交并比，供 NMS 使用。
double armorIoU(const ArmorDetection &lhs, const ArmorDetection &rhs) {
  const double left = std::max(lhs.left, rhs.left);
  const double top = std::max(lhs.top, rhs.top);
  const double right = std::min(lhs.left + lhs.width, rhs.left + rhs.width);
  const double bottom = std::min(lhs.top + lhs.height, rhs.top + rhs.height);
  const double intersection_width = right - left;
  const double intersection_height = bottom - top;
  if (intersection_width <= 0.0 || intersection_height <= 0.0)
    return 0.0;
  const double intersection = intersection_width * intersection_height;
  const double area = static_cast<double>(lhs.width) * lhs.height;
  const double other_area = static_cast<double>(rhs.width) * rhs.height;
  const double total = area + other_area - intersection;
  if (total <= 0.0)
    return 0.0;
  return intersection / total;
}

// 贪心 IoU 非极大值抑制：按分数降序，交并比严格大于阈值时抑制。
std::vector<int> armorNms(const std::vector<ArmorDetection> &detections,
                          float nms_threshold) {
  std::vector<int> order(detections.size());
  for (size_t i = 0; i < order.size(); ++i)
    order[i] = static_cast<int>(i);
  std::stable_sort(order.begin(), order.end(), [&detections](int lhs, int rhs) {
    return detections[lhs].score > detections[rhs].score;
  });
  std::vector<char> suppressed(detections.size(), 0);
  std::vector<int> keep;
  for (size_t i = 0; i < order.size(); ++i) {
    const int index = order[i];
    if (suppressed[index])
      continue;
    keep.push_back(index);
    for (size_t j = i + 1; j < order.size(); ++j) {
      const int other = order[j];
      if (suppressed[other])
        continue;
      if (armorIoU(detections[index], detections[other]) >
          static_cast<double>(nms_threshold))
        suppressed[other] = 1;
    }
  }
  return keep;
}

}  // namespace

void ArmorLetterbox::toOriginal(float x, float y, float *out_x, float *out_y) const {
  if (out_x != nullptr)
    *out_x = (x - static_cast<float>(pad_x)) / scale + static_cast<float>(roi_x);
  if (out_y != nullptr)
    *out_y = (y - static_cast<float>(pad_y)) / scale + static_cast<float>(roi_y);
}

ArmorLetterbox armorLetterbox(const ArmorImage &image, int input_width, int input_height) {
  ArmorLetterbox box;
  box.origin_width = image.width;
  box.origin_height = image.height;
  box.input_width = input_width;
  box.input_height = input_height;
  ArmorRoiRect roi{};
  if (image.rgb == nullptr || input_width <= 0 || input_height <= 0 ||
      !resolveArmorRoi(image, &roi))
    return box;

  box.origin_width = roi.width;
  box.origin_height = roi.height;
  box.roi_x = roi.x;
  box.roi_y = roi.y;

  const float scale = std::min(static_cast<float>(input_height) / roi.height,
                               static_cast<float>(input_width) / roi.width);
  const int resized_width =
      std::min(input_width, static_cast<int>(std::round(roi.width * scale)));
  const int resized_height =
      std::min(input_height, static_cast<int>(std::round(roi.height * scale)));
  if (resized_width == 0 || resized_height == 0)
    return box;

  box.scale = scale;
  box.resized_width = resized_width;
  box.resized_height = resized_height;
  box.pad_x = std::max(0, (input_width - resized_width) / 2);
  box.pad_y = std::max(0, (input_height - resized_height) / 2);
  box.valid = true;
  return box;
}

bool writeArmorInputRgbU8(const ArmorImage &image, const ArmorLetterbox &box,
                          std::vector<uint8_t> *out) {
  ArmorRoiRect roi{};
  if (out == nullptr || !validateImageAndBox(image, box, &roi))
    return false;
  return writeLetterboxRgb<U8Traits>(image, roi, box, out);
}

bool writeArmorInputRgbFloat(const ArmorImage &image, const ArmorLetterbox &box,
                             std::vector<float> *out) {
  ArmorRoiRect roi{};
  if (out == nullptr || !validateImageAndBox(image, box, &roi))
    return false;
  return writeLetterboxRgb<FloatTraits>(image, roi, box, out);
}

const std::array<uint16_t, 256> &armorBf16InputLut() {
  // float(v)/255.0f 后取高 16 位：与基线 cvimodel 的输入 cast 实测一致（截断）。
  alignas(16) static const std::array<uint16_t, 256> table = [] {
    std::array<uint16_t, 256> values{};
    for (int index = 0; index < 256; ++index) {
      const float normalized = static_cast<float>(index) / 255.0f;
      uint32_t bits = 0;
      std::memcpy(&bits, &normalized, sizeof(bits));
      values[static_cast<size_t>(index)] = static_cast<uint16_t>(bits >> 16);
    }
    return values;
  }();
  return table;
}

bool writeArmorInputRgbBf16(const ArmorImage &image, const ArmorLetterbox &box,
                            std::vector<uint16_t> *out) {
  ArmorRoiRect roi{};
  if (out == nullptr || !validateImageAndBox(image, box, &roi))
    return false;
  const std::size_t plane =
      static_cast<std::size_t>(box.input_width) * box.input_height;
  if (out->size() != plane * 3)
    out->resize(plane * 3);
  return writeArmorInputRgbBf16To(image, box, out->data(), out->size());
}

bool checkArmorUint8InputContract(const char *name, float qscale, int zero_point,
                                  int pixel_format, std::string *error) {
  const std::string tensor_name = name == nullptr ? std::string() : std::string(name);
  if (tensor_name != kArmorUint8InputName) {
    if (error != nullptr) {
      *error = "input name \"" + tensor_name + "\" != \"" + kArmorUint8InputName + "\"";
    }
    return false;
  }
  if (qscale != 1.0f || zero_point != 0) {
    if (error != nullptr) {
      *error = "qscale " + std::to_string(qscale) + ", zero_point " +
               std::to_string(zero_point) + " != 1 / 0";
    }
    return false;
  }
  if (pixel_format != kArmorUint8PixelFormatRgbPlanar) {
    if (error != nullptr) {
      *error = "pixel_format " + std::to_string(pixel_format) + " != " +
               std::to_string(kArmorUint8PixelFormatRgbPlanar);
    }
    return false;
  }
  return true;
}

bool writeArmorInputRgbU8To(const ArmorImage &image, const ArmorLetterbox &box, uint8_t *out,
                            std::size_t capacity) {
  ArmorRoiRect roi{};
  if (out == nullptr || !validateImageAndBox(image, box, &roi))
    return false;
  const std::size_t required =
      static_cast<std::size_t>(box.input_width) * box.input_height * 3;
  if (capacity < required)
    return false;
  writeLetterboxRgbTo<U8Traits>(image, roi, box, out);
  return true;
}

bool writeArmorInputRgbFloatTo(const ArmorImage &image, const ArmorLetterbox &box, float *out,
                               std::size_t capacity) {
  ArmorRoiRect roi{};
  if (out == nullptr || !validateImageAndBox(image, box, &roi))
    return false;
  const std::size_t required =
      static_cast<std::size_t>(box.input_width) * box.input_height * 3;
  if (capacity < required)
    return false;
  writeLetterboxRgbTo<FloatTraits>(image, roi, box, out);
  return true;
}

bool writeArmorInputRgbBf16To(const ArmorImage &image, const ArmorLetterbox &box,
                              uint16_t *out, std::size_t capacity) {
  ArmorRoiRect roi{};
  if (out == nullptr || !validateImageAndBox(image, box, &roi))
    return false;
  const std::size_t required =
      static_cast<std::size_t>(box.input_width) * box.input_height * 3;
  if (capacity < required)
    return false;
#if defined(NANO_ARMOR_VISION_C906_RVV07)
  if (writeArmorInputRgbBf16RvvUnscaled(image, roi, box, out))
    return true;
#endif
  writeLetterboxRgbTo<Bf16Traits>(image, roi, box, out);
  return true;
}

float armorCandidateConfidence(const float *tensor, int candidates, int candidate_index,
                               int *class_id) {
  if (tensor == nullptr || candidates <= 0 || candidate_index < 0 ||
      candidate_index >= candidates) {
    if (class_id != nullptr)
      *class_id = -1;
    return -std::numeric_limits<float>::infinity();
  }
  int best_class = 0;
  float best_score = tensor[static_cast<size_t>(4) * candidates + candidate_index];
  for (int index = 1; index < kArmorClassCount; ++index) {
    const float score =
        tensor[static_cast<size_t>(4 + index) * candidates + candidate_index];
    if (score > best_score) {
      best_score = score;
      best_class = index;
    }
  }
  if (class_id != nullptr)
    *class_id = best_class;
  return best_score;
}

void armorBoundingRect(const std::array<ArmorPoint, kArmorPointCount> &points, int *left,
                       int *top, int *width, int *height) {
  double min_x = points[0].x;
  double max_x = points[0].x;
  double min_y = points[0].y;
  double max_y = points[0].y;
  for (int index = 1; index < kArmorPointCount; ++index) {
    min_x = std::min(min_x, static_cast<double>(points[index].x));
    max_x = std::max(max_x, static_cast<double>(points[index].x));
    min_y = std::min(min_y, static_cast<double>(points[index].y));
    max_y = std::max(max_y, static_cast<double>(points[index].y));
  }
  const int origin_x = static_cast<int>(std::floor(min_x));
  const int origin_y = static_cast<int>(std::floor(min_y));
  const int far_x = static_cast<int>(std::floor(max_x));
  const int far_y = static_cast<int>(std::floor(max_y));
  if (left != nullptr)
    *left = origin_x;
  if (top != nullptr)
    *top = origin_y;
  if (width != nullptr)
    *width = far_x - origin_x + 1;
  if (height != nullptr)
    *height = far_y - origin_y + 1;
}

std::array<ArmorPoint, kArmorPointCount> armorPlateCornersInProjectOrder(
    const ArmorDetection &detection) {
  std::array<ArmorPoint, kArmorPointCount> ordered{};
  for (int index = 0; index < kArmorPointCount; ++index)
    ordered[index] = detection.points[kArmorToProjectCornerOrder[index]];
  return ordered;
}

namespace {

// 候选按原索引顺序进入同一后处理；置信度仍由公开的严格 argmax 实现给出。
void appendArmorCandidate(const float *tensor, const ArmorDecodeOptions &options,
                          const ArmorLetterbox &box, int index,
                          std::vector<ArmorDetection> *candidates) {
  int class_id = -1;
  const float score = armorCandidateConfidence(tensor, options.candidates, index, &class_id);
  if (!std::isfinite(score) || score < options.score_threshold)
    return;

  int color_id = 0;
  float best_color = tensor[index];
  for (int color = 1; color < kArmorColorCount; ++color) {
    const float value =
        tensor[static_cast<size_t>(color) * options.candidates + index];
    if (value > best_color) {
      best_color = value;
      color_id = color;
    }
  }
  if (!std::isfinite(best_color))
    return;
  if (color_id == static_cast<int>(ArmorColorId::kPurple))
    return;
  if (color_id == static_cast<int>(ArmorColorId::kBlue) &&
      options.my_color == ArmorSelfColor::kBlue)
    return;
  if (color_id == static_cast<int>(ArmorColorId::kRed) &&
      options.my_color == ArmorSelfColor::kRed)
    return;

  ArmorDetection detection;
  detection.class_id = class_id;
  detection.color_id = color_id;
  detection.score = score;
  detection.size = (class_id == 1 || class_id == 7) ? 1 : 0;
  bool finite = true;
  for (int point = 0; point < kArmorPointCount; ++point) {
    const float x =
        tensor[static_cast<size_t>(13 + point * 2) * options.candidates + index];
    const float y =
        tensor[static_cast<size_t>(13 + point * 2 + 1) * options.candidates + index];
    if (!std::isfinite(x) || !std::isfinite(y)) {
      finite = false;
      break;
    }
    box.toOriginal(x, y, &detection.points[point].x, &detection.points[point].y);
  }
  if (!finite)
    return;

  // 与上游一致：任一关键点落在有效输入区域（整图或 ROI）范围外即丢弃该检测。
  const float min_x = static_cast<float>(box.roi_x);
  const float min_y = static_cast<float>(box.roi_y);
  const float max_x = static_cast<float>(box.roi_x + box.origin_width);
  const float max_y = static_cast<float>(box.roi_y + box.origin_height);
  for (const ArmorPoint &point : detection.points) {
    if (point.x < min_x || point.y < min_y || point.x > max_x || point.y > max_y)
      return;
  }

  armorBoundingRect(detection.points, &detection.left, &detection.top,
                    &detection.width, &detection.height);
  candidates->push_back(detection);
}

void appendArmorCandidatesScalar(const float *tensor, const ArmorDecodeOptions &options,
                                 const ArmorLetterbox &box, int first, int last,
                                 std::vector<ArmorDetection> *candidates) {
  for (int index = first; index < last; ++index)
    appendArmorCandidate(tensor, options, box, index, candidates);
}

void finishArmorDecode(std::vector<ArmorDetection> *candidates,
                       const ArmorDecodeOptions &options, ArmorDecodeResult *result) {
  result->ok = true;
  const std::vector<int> keep = armorNms(*candidates, options.nms_threshold);
  result->detections.reserve(keep.size());
  for (const int index : keep)
    result->detections.push_back((*candidates)[static_cast<size_t>(index)]);
}

#if defined(NANO_ARMOR_VISION_C906_RVV07)
// 按 32 个候选一块检查九个类别是否存在至少一个达到阈值的值。命中只缩小
// 标量复核范围；首个 dense 块起恢复原索引顺序的完整标量扫描。
void appendArmorCandidatesRvv(const float *tensor, const ArmorDecodeOptions &options,
                              const ArmorLetterbox &box,
                              std::vector<ArmorDetection> *candidates) {
  if (options.score_threshold == 0.0f) {
    appendArmorCandidatesScalar(tensor, options, box, 0, options.candidates,
                                candidates);
    return;
  }

  for (int base = 0; base < options.candidates;) {
    const int remaining = options.candidates - base;
    const word_type requested_vl = static_cast<word_type>(std::min(remaining, 32));
    const word_type vl = vsetvl_e32m8(requested_vl);
    vbool4_t mask = vmfge_vf_f32m8_b4(
        vle32_v_f32m8(
            tensor + static_cast<std::size_t>(4) * options.candidates + base, vl),
        options.score_threshold, vl);
    for (int class_index = 1; class_index < kArmorClassCount; ++class_index) {
      const float *row =
          tensor +
          static_cast<std::size_t>(4 + class_index) * options.candidates + base;
      const vbool4_t current =
          vmfge_vf_f32m8_b4(vle32_v_f32m8(row, vl), options.score_threshold, vl);
      mask = vmor_mm_b4(mask, current, vl);
    }

    const word_type hits = vcpop_m_b4(mask, vl);
    const word_type dense_cutoff =
        static_cast<word_type>((static_cast<std::size_t>(vl) + 3U) / 4U);
    if (hits >= dense_cutoff) {
      appendArmorCandidatesScalar(tensor, options, box, base, options.candidates,
                                  candidates);
      return;
    }

    std::array<int, 32> hit_indices{};
    std::size_t hit_count = 0;
    for (;;) {
      const long first = static_cast<long>(vfirst_m_b4(mask, vl));
      if (first < 0)
        break;
      hit_indices[hit_count++] = base + static_cast<int>(first);
      const vbool4_t first_bit = vmsof_m_b4(mask, vl);
      mask = vmxor_mm_b4(mask, first_bit, vl);
    }
    for (std::size_t hit = 0; hit < hit_count; ++hit)
      appendArmorCandidate(tensor, options, box, hit_indices[hit], candidates);
    base += static_cast<int>(vl);
  }
}
#endif

}  // namespace

ArmorDecodeResult decodeArmorV8(const float *tensor, const ArmorDecodeOptions &options,
                                const ArmorLetterbox &box) {
  ArmorDecodeResult result;
  if (tensor == nullptr) {
    result.error = "null tensor";
    return result;
  }
  if (options.features != kArmorFeatureCount) {
    result.error = "features must be exactly 21";
    return result;
  }
  if (options.candidates <= 0) {
    result.error = "candidate count must be positive";
    return result;
  }
  if (!box.valid) {
    result.error = "invalid letterbox transform";
    return result;
  }
  if (!std::isfinite(options.score_threshold) || !std::isfinite(options.nms_threshold) ||
      options.score_threshold < 0.0f || options.score_threshold > 1.0f ||
      options.nms_threshold < 0.0f || options.nms_threshold > 1.0f) {
    result.error = "threshold outside [0, 1] or non-finite";
    return result;
  }
  const std::size_t required = static_cast<std::size_t>(options.features) *
                               static_cast<std::size_t>(options.candidates);
  if (options.tensor_length != 0 && options.tensor_length < required) {
    result.error = "tensor shorter than features * candidates";
    return result;
  }

  std::vector<ArmorDetection> candidates;
#if defined(NANO_ARMOR_VISION_C906_RVV07)
  // 九个类别行的起始地址都须满足 16 字节对齐，否则保留公开接口的标量路径。
  const bool rvv_rows_aligned =
      (reinterpret_cast<std::uintptr_t>(tensor) & 15U) == 0U &&
      options.candidates % 4 == 0;
  if (rvv_rows_aligned)
    appendArmorCandidatesRvv(tensor, options, box, &candidates);
  else
    appendArmorCandidatesScalar(tensor, options, box, 0, options.candidates,
                                &candidates);
#else
  appendArmorCandidatesScalar(tensor, options, box, 0, options.candidates,
                              &candidates);
#endif
  finishArmorDecode(&candidates, options, &result);
  return result;
}

}  // namespace nano_armor_vision
