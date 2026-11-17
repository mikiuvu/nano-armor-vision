/**
 * @file npu_runtime.hpp
 * @brief CVI NPU 运行时（libcviruntime.so）的 RAII 封装：一个 RuntimeModel 拥有库句柄、模型句柄与
 *        输入/输出张量引用，析构时先清理模型再关闭库句柄。
 * @note 本头文件不包含板端 SDK 头。张量元数据以普通类型快照暴露，SDK 的 CVI_FMT 与
 *       CVI_NN_PIXEL_FORMAT_E 只以 int 数值传递，SDK 返回的字符串已拷贝。
 *       构造失败抛出 std::runtime_error，抛出前已回收已持有的模型与库句柄。
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nano_armor_vision {

/** @brief 张量元数据快照；字段取自 CVI_NN_GetInputOutputTensors 的 CVI_TENSOR，不持有 SDK 指针。 */
struct RuntimeTensorInfo {
  std::string name;            ///< SDK 张量名；SDK 给空指针时为空串
  bool name_present{false};    ///< SDK 是否给出名字，用于区分空名与空指针
  std::vector<int64_t> shape;  ///< 各维长度
  int format{0};               ///< CVI_FMT 数值
  std::size_t count{0};        ///< 元素个数
  std::size_t mem_size{0};     ///< 字节数
  float qscale{1.0f};          ///< 量化 scale
  int32_t zero_point{0};       ///< 量化零点
  int pixel_format{0};         ///< CVI_NN_PIXEL_FORMAT_E 数值
};

/** @brief 张量数据类型名（fp32/bf16/uint8 等），未知返回 unknown。 */
std::string runtimeFormatName(int format);
/** @brief 张量像素格式名（rgb-planar 等），未知返回 other。 */
std::string runtimePixelFormatName(int pixel_format);
/** @brief 形状串，各维以逗号连接。 */
std::string runtimeShapeString(const std::vector<int64_t>& shape);

/**
 * @brief 已注册的 NPU 模型及其运行时资源；不可拷贝、不可移动。
 * @note 本装甲模型固定单输入单输出；构造时校验输入/输出契约（形状、元素数、字节数、dtype；
 *       uint8 输入额外核对张量名、qscale、zero_point 与像素格式）。
 */
class RuntimeModel {
 public:
  /**
   * @brief 加载运行库并注册模型。
   * @param model_path cvimodel 路径。
   * @param library_path 运行库路径，默认 libcviruntime.so。
   * @throw std::runtime_error 库打开、符号解析、模型注册或张量获取失败；抛出前已清理已持有资源。
   */
  explicit RuntimeModel(const std::string& model_path,
                        const std::string& library_path = "libcviruntime.so");
  ~RuntimeModel() noexcept;

  RuntimeModel(const RuntimeModel&) = delete;
  RuntimeModel& operator=(const RuntimeModel&) = delete;
  RuntimeModel(RuntimeModel&&) = delete;
  RuntimeModel& operator=(RuntimeModel&&) = delete;

  const std::vector<RuntimeTensorInfo>& inputs() const;
  const std::vector<RuntimeTensorInfo>& outputs() const;
  const RuntimeTensorInfo& input() const;
  const RuntimeTensorInfo& output() const;

  const std::string& modelTarget() const;
  bool hasModelTarget() const;
  int modelVersionMajor() const;
  int modelVersionMinor() const;
  /** @brief 仅 CVI_NN_RegisterModel 本身的耗时，单位毫秒。 */
  double registerMs() const;
  /** @brief 注册前的 VmRSS 快照，单位 KB。 */
  std::size_t rssBeforeRegisterKb() const;

  /** @brief 首个输入张量的数据指针；SDK 返回空指针时抛出。 */
  void* inputData();
  /** @brief 首个输出张量的数据指针；SDK 返回空指针时抛出。 */
  void* outputData();
  /** @brief 执行一次 CVI_NN_Forward；SDK 返回非零时抛出。 */
  void forward();

 private:
  struct Impl;
  Impl* impl_{nullptr};

  void Reset() noexcept;
};

}  // namespace nano_armor_vision
