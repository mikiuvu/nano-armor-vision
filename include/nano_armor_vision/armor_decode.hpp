/**
 * @file armor_decode.hpp
 * @brief 装甲板检测模型的 CPU 侧 letterbox 预处理与 v8-21 输出解码。
 * @note 只依赖 C++17 标准库，不依赖 OpenCV、Eigen 或量化运行时；张量按行主序
 *       [features][candidates] 读取，即第 f 个特征第 i 个候选位于 data[f * candidates + i]。
 *
 * 契约来源（SZURPVision/26_NNDeployment_Lib_and_Detection_Models，commit
 * ccb5dfe09696edeea445ffb8f99adaa7c383ec3a，MIT License，见 LICENSES/SZURPVision-MIT.txt）：
 * - 预处理 network_preprocess.cpp：scale = min(H/h, W/w)，new = round(origin * scale)，
 *   pad 居中取整，灰度填充 124，双线性缩放。
 * - 解码 network_postprocess.cpp V8_21InfantryPostProcessor：颜色特征 [0,4)、类别特征 [4,13)、
 *   关键点特征 [13,21)，类别得分直接作为置信度（模型已内置 Sigmoid），NMS 为 IoU 贪心，
 *   阈值默认 0.2；颜色 3（紫）与己方颜色被丢弃。
 *
 * 运行时张量契约：
 * - 输入 images（或 uint8 原始输入 images_raw）：1x3x480x640，RGB NCHW。
 * - 输出 graph_output_cast_0_Concat_f32：1x21x6300x1（fp32），拼接顺序为颜色(4)|类别(9)|关键点(8)。
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nano_armor_vision {

constexpr int kArmorInputWidth = 640;
constexpr int kArmorInputHeight = 480;
constexpr int kArmorFeatureCount = 21;
constexpr int kArmorCandidateCount = 6300;
constexpr int kArmorColorCount = 4;
constexpr int kArmorClassCount = 9;
constexpr int kArmorPointCount = 4;
constexpr float kArmorDefaultScoreThreshold = 0.5f;
constexpr float kArmorDefaultNmsThreshold = 0.2f;
constexpr uint8_t kArmorLetterboxFill = 124;

/**
 * @brief 计算 YOLOv8 三尺度检测头（stride 8/16/32）对应的候选总数。
 * @param input_width 模型输入宽 px，须为 32 的正整数倍且不超过 4096。
 * @param input_height 模型输入高 px，须为 32 的正整数倍且不超过 4096。
 * @return 合法时返回 (W/8)*(H/8) + (W/16)*(H/16) + (W/32)*(H/32)，否则返回 0。
 */
int armorExpectedCandidateCount(int input_width, int input_height);

// uint8 输入契约：模型输入张量名与 SDK 像素格式枚举值（CVI_NN_PIXEL_RGB_PLANAR = 2）。
constexpr const char* kArmorUint8InputName = "images_raw";
constexpr int kArmorUint8PixelFormatRgbPlanar = 2;

/**
 * @brief 校验 uint8 输入张量是否符合"原始 RGB8 平面像素"契约。
 * @param name SDK 张量名，须等于 kArmorUint8InputName。
 * @param qscale SDK 量化 scale，原始像素要求 1。
 * @param zero_point SDK 量化零点，原始像素要求 0。
 * @param pixel_format SDK 像素格式枚举值，须等于 kArmorUint8PixelFormatRgbPlanar。
 * @param error 非空时写入拒绝原因。
 * @return 四项全部匹配时返回 true。
 */
bool checkArmorUint8InputContract(const char* name, float qscale, int zero_point,
                                  int pixel_format, std::string* error);

/** @brief 类别名称，索引即 class_id；与上游 m_armor_names 一致。 */
extern const std::array<const char*, kArmorClassCount> kArmorClassNames;
/** @brief 颜色名称，索引即 color_id；与上游 m_color_names 一致。 */
extern const std::array<const char*, kArmorColorCount> kArmorColorNames;

/** @brief 颜色类别；kPurple 为异常色，解码阶段直接丢弃。 */
enum class ArmorColorId : int {
  kBlue = 0,
  kRed = 1,
  kWhite = 2,
  kPurple = 3,
};

/** @brief 调用方颜色过滤；语义与上游 my_color 一致。 */
enum class ArmorSelfColor : int {
  kRed = 0,   ///< 我方红色，丢弃红色装甲板
  kBlue = 1,  ///< 我方蓝色，丢弃蓝色装甲板
  kBoth = 2,  ///< 离线回放与演示，保留红蓝双方
};

/** @brief 未指定的己方颜色；配置校验阶段拒绝该值，避免缺字段时静默保留双方目标。 */
constexpr ArmorSelfColor kArmorSelfColorUnspecified = static_cast<ArmorSelfColor>(-1);

/** @brief RGB8 像素内存布局。 */
enum class ArmorPixelLayout : int {
  kRgbPacked = 0,  ///< 行主序交错排列 RGBRGB...（HWC）
  kRgbPlanar = 1,  ///< 连续三平面排列 RRR...GGG...BBB...（CHW）
};

/** @brief 原图内的零拷贝裁剪矩形（左上角坐标与宽高，px）；全零表示整幅原图。 */
struct ArmorRoiRect {
  int x{0};
  int y{0};
  int width{0};
  int height{0};

  constexpr bool empty() const noexcept { return width <= 0 || height <= 0; }
};

/** @brief RGB8 图像视图；不拥有像素。 */
struct ArmorImage {
  const uint8_t* rgb{nullptr};
  int width{0};
  int height{0};
  ArmorPixelLayout layout{ArmorPixelLayout::kRgbPacked};
  ArmorRoiRect roi{};
};

/** @brief letterbox 变换；坐标还原使用 toOriginal。 */
struct ArmorLetterbox {
  int origin_width{0};
  int origin_height{0};
  int roi_x{0};
  int roi_y{0};
  int input_width{0};
  int input_height{0};
  int resized_width{0};
  int resized_height{0};
  float scale{1.0f};
  int pad_x{0};
  int pad_y{0};
  bool valid{false};

  /**
   * @brief 网络输入像素坐标还原到原图像素坐标。
   * @param x 网络输入横坐标 px。
   * @param y 网络输入纵坐标 px。
   * @param out_x 原图横坐标 px；非空时写入。
   * @param out_y 原图纵坐标 px；非空时写入。
   */
  void toOriginal(float x, float y, float* out_x, float* out_y) const;
};

/**
 * @brief 计算 letterbox 变换，不写像素。
 * @param image 源 RGB8 图像。
 * @param input_width 模型输入宽 px，必须为正。
 * @param input_height 模型输入高 px，必须为正。
 * @return 变换；尺寸非法、缩放后边长为 0 时 valid=false。
 */
ArmorLetterbox armorLetterbox(const ArmorImage& image, int input_width, int input_height);

/** @brief 按 letterbox 生成 RGB NCHW u8 输入张量，输出长度 3*input_width*input_height。 */
bool writeArmorInputRgbU8(const ArmorImage& image, const ArmorLetterbox& box,
                          std::vector<uint8_t>* out);

/** @brief 按 letterbox 生成 RGB NCHW float 输入张量，取值 0..1。 */
bool writeArmorInputRgbFloat(const ArmorImage& image, const ArmorLetterbox& box,
                             std::vector<float>* out);

/**
 * @brief u8 归一化值到 bf16 的转换表：`float(v) / 255.0f` 取高 16 位（截断）。
 * @note 对应 `model_deploy --quant_input` 生成的 native bf16 输入模型。
 */
const std::array<uint16_t, 256>& armorBf16InputLut();

/** @brief 按 letterbox 生成 RGB NCHW bf16 输入张量，取值由 armorBf16InputLut 给出。 */
bool writeArmorInputRgbBf16(const ArmorImage& image, const ArmorLetterbox& box,
                            std::vector<uint16_t>* out);

/** @brief 直接写入调用方缓冲的 u8 版本；capacity 小于 3*input_width*input_height 时返回 false。 */
bool writeArmorInputRgbU8To(const ArmorImage& image, const ArmorLetterbox& box, uint8_t* out,
                            std::size_t capacity);

/** @brief 直接写入调用方缓冲的 float 版本。 */
bool writeArmorInputRgbFloatTo(const ArmorImage& image, const ArmorLetterbox& box, float* out,
                               std::size_t capacity);

/** @brief 直接写入调用方缓冲的 bf16 版本。 */
bool writeArmorInputRgbBf16To(const ArmorImage& image, const ArmorLetterbox& box,
                              uint16_t* out, std::size_t capacity);

/** @brief 原图像素坐标点。 */
struct ArmorPoint {
  float x{0.0f};
  float y{0.0f};
};

/** @brief 单个装甲板检测；关键点顺序按模型输出为左上、左下、右下、右上。 */
struct ArmorDetection {
  int class_id{-1};
  int color_id{-1};
  int size{0};  ///< 0 小装甲板，1 大装甲板（class_id 1 英雄、7 基地）
  float score{0.0f};
  std::array<ArmorPoint, kArmorPointCount> points{};
  int left{0};
  int top{0};
  int width{0};
  int height{0};
};

/** @brief 解码参数；默认值对应上游 armor 路径。 */
struct ArmorDecodeOptions {
  int features{kArmorFeatureCount};  ///< 必须等于 21，仅支持 v8-21 布局
  int candidates{kArmorCandidateCount};
  float score_threshold{kArmorDefaultScoreThreshold};  ///< 有限且落在 [0,1]
  float nms_threshold{kArmorDefaultNmsThreshold};      ///< 有限且落在 [0,1]
  ArmorSelfColor my_color{ArmorSelfColor::kBoth};
  std::size_t tensor_length{0};  ///< 张量 float 个数；0 表示调用方保证长度足够
};

/** @brief 解码结果；ok=false 时 error 说明拒绝原因，detections 为空。 */
struct ArmorDecodeResult {
  bool ok{false};
  std::string error;
  std::vector<ArmorDetection> detections;
};

/**
 * @brief 解码 v8-21 输出为装甲板检测。
 * @param tensor 行主序 float 张量，第 f 特征第 i 候选位于 tensor[f * candidates + i]。
 * @param options 特征数、候选数、阈值与己方颜色。
 * @param box 预处理得到的 letterbox，用于把关键点还原到原图；须 valid。
 * @return 结果；张量为空、形状或阈值非法、letterbox 无效时 ok=false 并给出 error。
 */
ArmorDecodeResult decodeArmorV8(const float* tensor, const ArmorDecodeOptions& options,
                                const ArmorLetterbox& box);

/** @brief 单个候选的置信度：类别特征区间的最大值；输入非法时返回负无穷。 */
float armorCandidateConfidence(const float* tensor, int candidates, int candidate_index,
                               int* class_id);

/** @brief 装甲板包围盒；与 cv::boundingRect 对点集的结果一致。 */
void armorBoundingRect(const std::array<ArmorPoint, kArmorPointCount>& points, int* left,
                       int* top, int* width, int* height);

// 模型原始点序（左上、左下、右下、右上）到项目角点顺序（左下、左上、右上、右下）的索引映射。
constexpr std::array<int, kArmorPointCount> kArmorToProjectCornerOrder{1, 0, 3, 2};

/** @brief 按 kArmorToProjectCornerOrder 重排四角。 */
std::array<ArmorPoint, kArmorPointCount> armorPlateCornersInProjectOrder(
    const ArmorDetection& detection);

}  // namespace nano_armor_vision
