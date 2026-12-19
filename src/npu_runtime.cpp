/**
 * @file npu_runtime.cpp
 * @brief npu_runtime.hpp 的实现：dlopen/dlsym libcviruntime.so，注册模型并管理张量生命周期。
 */
#include "nano_armor_vision/npu_runtime.hpp"

#include <chrono>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "cviruntime.h"
#include "nano_armor_vision/armor_decode.hpp"

// 通用头中的 RGB_PLANAR 数值必须与真实 SDK 枚举一致；库单独集成时同样由 SDK 头绑定。
static_assert(static_cast<int>(CVI_NN_PIXEL_RGB_PLANAR) ==
                  nano_armor_vision::kArmorUint8PixelFormatRgbPlanar,
              "CVI_NN_PIXEL_RGB_PLANAR != kArmorUint8PixelFormatRgbPlanar");

namespace nano_armor_vision {
namespace {

struct RuntimeApi {
  CVI_RC (*RegisterModel)(const char *, CVI_MODEL_HANDLE *) = nullptr;
  CVI_RC (*CleanupModel)(CVI_MODEL_HANDLE) = nullptr;
  CVI_RC (*GetInputOutputTensors)(CVI_MODEL_HANDLE, CVI_TENSOR **, int32_t *, CVI_TENSOR **, int32_t *) = nullptr;
  CVI_RC (*Forward)(CVI_MODEL_HANDLE, CVI_TENSOR[], int32_t, CVI_TENSOR[], int32_t) = nullptr;
  CVI_RC (*GetModelVersion)(CVI_MODEL_HANDLE, int32_t *, int32_t *) = nullptr;
  const char *(*GetModelTarget)(CVI_MODEL_HANDLE) = nullptr;
  void *(*TensorPtr)(CVI_TENSOR *) = nullptr;
};

template <typename T>
T Resolve(void *handle, const char *symbol) {
  void *address = dlsym(handle, symbol);
  if (address == nullptr) {
    throw std::runtime_error(std::string("missing symbol ") + symbol + ": " + dlerror());
  }
  return reinterpret_cast<T>(address);
}

RuntimeApi ResolveApi(void *library) {
  RuntimeApi api;
  api.RegisterModel = Resolve<decltype(api.RegisterModel)>(library, "CVI_NN_RegisterModel");
  api.CleanupModel = Resolve<decltype(api.CleanupModel)>(library, "CVI_NN_CleanupModel");
  api.GetInputOutputTensors =
      Resolve<decltype(api.GetInputOutputTensors)>(library, "CVI_NN_GetInputOutputTensors");
  api.Forward = Resolve<decltype(api.Forward)>(library, "CVI_NN_Forward");
  api.GetModelVersion = Resolve<decltype(api.GetModelVersion)>(library, "CVI_NN_GetModelVersion");
  api.GetModelTarget = Resolve<decltype(api.GetModelTarget)>(library, "CVI_NN_GetModelTarget");
  api.TensorPtr = Resolve<decltype(api.TensorPtr)>(library, "CVI_NN_TensorPtr");
  return api;
}

// 注册前的 VmRSS 快照，与 runner 的报告字段 before 同一采样边界。
std::size_t ReadVmRssKb() {
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    if (line.rfind("VmRSS:", 0) == 0) {
      std::istringstream stream(line.substr(6));
      std::size_t value = 0;
      stream >> value;
      return value;
    }
  }
  return 0;
}

// CVI_TENSOR 的字符串字段归 SDK 所有，快照时立即拷贝，避免 dlclose 后悬空。
RuntimeTensorInfo SnapshotTensor(const CVI_TENSOR &tensor) {
  // SDK 可能给出超过 CVI_SHAPE::dim 容量的 rank；越界读取前先拒绝。
  if (tensor.shape.dim_size > static_cast<std::size_t>(CVI_DIM_MAX)) {
    throw std::runtime_error("tensor rank " + std::to_string(tensor.shape.dim_size) +
                             " exceeds CVI_DIM_MAX " + std::to_string(CVI_DIM_MAX));
  }
  RuntimeTensorInfo info;
  info.name_present = tensor.name != nullptr;
  if (info.name_present) {
    info.name = tensor.name;
  }
  info.shape.assign(tensor.shape.dim, tensor.shape.dim + tensor.shape.dim_size);
  info.format = static_cast<int>(tensor.fmt);
  info.count = tensor.count;
  info.mem_size = tensor.mem_size;
  info.qscale = tensor.qscale;
  info.zero_point = tensor.zero_point;
  info.pixel_format = static_cast<int>(tensor.pixel_format);
  return info;
}

// 输入张量契约：必须为 1x3xHxW，H/W 为 32 的正整数倍且不超过 4096，且元素数与字节数与 dtype 一致。
// 不满足时拒绝运行，避免按错误格式写出或覆盖越界。
bool CheckArmorInputTensor(const RuntimeTensorInfo &tensor, int *expected_candidates,
                           std::string *error) {
  if (tensor.shape.size() != 4 || tensor.shape[0] != 1 || tensor.shape[1] != 3) {
    *error = "input shape " + runtimeShapeString(tensor.shape) + " must be 1,3,H,W";
    return false;
  }
  const int64_t input_height = tensor.shape[2];
  const int64_t input_width = tensor.shape[3];
  const int candidates = (input_width > 0 && input_height > 0 &&
                          input_width <= 4096 && input_height <= 4096)
                             ? armorExpectedCandidateCount(static_cast<int>(input_width),
                                                           static_cast<int>(input_height))
                             : 0;
  if (candidates <= 0) {
    *error = "input shape " + runtimeShapeString(tensor.shape) +
             " requires H and W to be positive multiples of 32 in [32, 4096]";
    return false;
  }
  const std::size_t expected_count =
      static_cast<std::size_t>(input_width) * static_cast<std::size_t>(input_height) * 3u;
  if (tensor.count != expected_count) {
    *error = "input count " + std::to_string(tensor.count) + " != " +
             std::to_string(expected_count);
    return false;
  }
  std::size_t bytes_per_element = 0;
  if (tensor.format == CVI_FMT_FP32) {
    bytes_per_element = sizeof(float);
  } else if (tensor.format == CVI_FMT_BF16) {
    bytes_per_element = sizeof(uint16_t);
  } else if (tensor.format == CVI_FMT_UINT8) {
    bytes_per_element = sizeof(uint8_t);
  } else {
    *error = "unsupported input fmt " + runtimeFormatName(tensor.format);
    return false;
  }
  const std::size_t expected_bytes = expected_count * bytes_per_element;
  if (tensor.mem_size != expected_bytes) {
    *error = "input mem_size " + std::to_string(tensor.mem_size) + " != " +
             std::to_string(expected_bytes);
    return false;
  }
  // uint8 输入必须是原始 RGB8 平面像素：名称、qscale/zero_point 与像素格式逐项核对。
  if (tensor.format == CVI_FMT_UINT8) {
    if (!checkArmorUint8InputContract(tensor.name_present ? tensor.name.c_str() : nullptr,
                                      tensor.qscale, tensor.zero_point, tensor.pixel_format,
                                      error)) {
      return false;
    }
  }
  *expected_candidates = candidates;
  return true;
}

// 输出张量契约：v8-21 拼接输出必须是 fp32 的 1x21xNx1（N 与输入尺寸对应的三尺度网格总数一致）。
bool CheckArmorOutputTensor(const RuntimeTensorInfo &tensor, int expected_candidates,
                            std::string *error) {
  const int64_t expected_features = kArmorFeatureCount;
  const std::size_t expected_count =
      static_cast<std::size_t>(expected_features) * static_cast<std::size_t>(expected_candidates);
  if (tensor.format != CVI_FMT_FP32) {
    *error = "expected fp32 output, got " + runtimeFormatName(tensor.format);
    return false;
  }
  if (tensor.shape.size() != 4 || tensor.shape[0] != 1 || tensor.shape[1] != expected_features ||
      tensor.shape[2] != expected_candidates || tensor.shape[3] != 1) {
    *error = "output shape " + runtimeShapeString(tensor.shape) + " != 1,21," +
             std::to_string(expected_candidates) + ",1";
    return false;
  }
  if (tensor.count != expected_count) {
    *error =
        "output count " + std::to_string(tensor.count) + " != " + std::to_string(expected_count);
    return false;
  }
  if (tensor.mem_size != expected_count * sizeof(float)) {
    *error = "output mem_size " + std::to_string(tensor.mem_size) + " != " +
             std::to_string(expected_count * sizeof(float));
    return false;
  }
  return true;
}

}  // namespace

std::string runtimeFormatName(int format) {
  switch (static_cast<CVI_FMT>(format)) {
    case CVI_FMT_FP32: return "fp32";
    case CVI_FMT_INT32: return "int32";
    case CVI_FMT_UINT32: return "uint32";
    case CVI_FMT_BF16: return "bf16";
    case CVI_FMT_INT16: return "int16";
    case CVI_FMT_UINT16: return "uint16";
    case CVI_FMT_INT8: return "int8";
    case CVI_FMT_UINT8: return "uint8";
    default: return "unknown";
  }
}

std::string runtimePixelFormatName(int pixel_format) {
  switch (static_cast<CVI_NN_PIXEL_FORMAT_E>(pixel_format)) {
    case CVI_NN_PIXEL_RGB_PACKED: return "rgb-packed";
    case CVI_NN_PIXEL_BGR_PACKED: return "bgr-packed";
    case CVI_NN_PIXEL_RGB_PLANAR: return "rgb-planar";
    case CVI_NN_PIXEL_BGR_PLANAR: return "bgr-planar";
    case CVI_NN_PIXEL_YUV_NV12: return "yuv-nv12";
    case CVI_NN_PIXEL_YUV_NV21: return "yuv-nv21";
    case CVI_NN_PIXEL_YUV_420_PLANAR: return "yuv-420-planar";
    case CVI_NN_PIXEL_GRAYSCALE: return "grayscale";
    case CVI_NN_PIXEL_TENSOR: return "tensor";
    case CVI_NN_PIXEL_RGBA_PLANAR: return "rgba-planar";
    default: return "other";
  }
}

std::string runtimeShapeString(const std::vector<int64_t> &shape) {
  std::ostringstream stream;
  for (size_t index = 0; index < shape.size(); ++index) {
    if (index != 0) {
      stream << ",";
    }
    stream << shape[index];
  }
  return stream.str();
}

struct RuntimeModel::Impl {
  void *library{nullptr};
  RuntimeApi api;
  CVI_MODEL_HANDLE model{nullptr};
  CVI_TENSOR *input_tensors{nullptr};
  CVI_TENSOR *output_tensors{nullptr};
  int32_t input_count{0};
  int32_t output_count{0};
  std::vector<RuntimeTensorInfo> inputs;
  std::vector<RuntimeTensorInfo> outputs;
  std::string target;
  bool target_present{false};
  int32_t major{0};
  int32_t minor{0};
  double register_ms{0.0};
  std::size_t rss_before_register_kb{0};
};

RuntimeModel::RuntimeModel(const std::string &model_path, const std::string &library_path)
    : impl_(new Impl()) {
  try {
    impl_->library = dlopen(library_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (impl_->library == nullptr) {
      throw std::runtime_error("dlopen " + library_path + " failed: " + dlerror());
    }
    impl_->api = ResolveApi(impl_->library);

    impl_->rss_before_register_kb = ReadVmRssKb();
    const auto register_begin = std::chrono::steady_clock::now();
    const CVI_RC register_status = impl_->api.RegisterModel(model_path.c_str(), &impl_->model);
    impl_->register_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - register_begin)
                             .count();
    if (register_status != 0 || impl_->model == nullptr) {
      throw std::runtime_error("CVI_NN_RegisterModel returned " + std::to_string(register_status));
    }

    if (impl_->api.GetModelVersion(impl_->model, &impl_->major, &impl_->minor) != 0) {
      throw std::runtime_error("CVI_NN_GetModelVersion failed");
    }
    const char *target = impl_->api.GetModelTarget(impl_->model);
    impl_->target_present = target != nullptr;
    if (impl_->target_present) {
      impl_->target = target;
    }

    if (impl_->api.GetInputOutputTensors(impl_->model, &impl_->input_tensors, &impl_->input_count,
                                         &impl_->output_tensors, &impl_->output_count) != 0) {
      throw std::runtime_error("CVI_NN_GetInputOutputTensors failed");
    }
    if (impl_->input_count != 1 || impl_->output_count != 1) {
      throw std::runtime_error("model must expose exactly one input and one output tensor");
    }
    // rc 为 0 但张量数组为空指针时不能解引用。
    if (impl_->input_tensors == nullptr || impl_->output_tensors == nullptr) {
      throw std::runtime_error("CVI_NN_GetInputOutputTensors returned null tensor arrays");
    }
    for (int32_t index = 0; index < impl_->input_count; ++index) {
      impl_->inputs.push_back(SnapshotTensor(impl_->input_tensors[index]));
    }
    for (int32_t index = 0; index < impl_->output_count; ++index) {
      impl_->outputs.push_back(SnapshotTensor(impl_->output_tensors[index]));
    }

    // 装甲模型输入/输出契约在构造期校验：不合格直接失败，调用方无需重复检查。
    std::string contract_error;
    int expected_candidates = 0;
    if (!CheckArmorInputTensor(impl_->inputs.front(), &expected_candidates, &contract_error)) {
      throw std::runtime_error("input tensor contract violated: " + contract_error);
    }
    if (!CheckArmorOutputTensor(impl_->outputs.front(), expected_candidates, &contract_error)) {
      throw std::runtime_error("output tensor contract violated: " + contract_error);
    }
  } catch (...) {
    Reset();
    throw;
  }
}

RuntimeModel::~RuntimeModel() noexcept { Reset(); }

void RuntimeModel::Reset() noexcept {
  if (impl_ == nullptr) {
    return;
  }
  // 清理错误只来自 SDK 返回值，不能从析构路径抛出；模型句柄先于库句柄释放。
  try {
    if (impl_->model != nullptr && impl_->api.CleanupModel != nullptr) {
      impl_->api.CleanupModel(impl_->model);
      impl_->model = nullptr;
    }
  } catch (...) {
  }
  if (impl_->library != nullptr) {
    dlclose(impl_->library);
    impl_->library = nullptr;
  }
  delete impl_;
  impl_ = nullptr;
}

const std::vector<RuntimeTensorInfo> &RuntimeModel::inputs() const { return impl_->inputs; }

const std::vector<RuntimeTensorInfo> &RuntimeModel::outputs() const { return impl_->outputs; }

const RuntimeTensorInfo &RuntimeModel::input() const { return impl_->inputs.front(); }

const RuntimeTensorInfo &RuntimeModel::output() const { return impl_->outputs.front(); }

const std::string &RuntimeModel::modelTarget() const { return impl_->target; }

bool RuntimeModel::hasModelTarget() const { return impl_->target_present; }

int RuntimeModel::modelVersionMajor() const { return impl_->major; }

int RuntimeModel::modelVersionMinor() const { return impl_->minor; }

double RuntimeModel::registerMs() const { return impl_->register_ms; }

std::size_t RuntimeModel::rssBeforeRegisterKb() const {
  return impl_->rss_before_register_kb;
}

void *RuntimeModel::inputData() {
  void *pointer = impl_->api.TensorPtr(&impl_->input_tensors[0]);
  if (pointer == nullptr) {
    throw std::runtime_error("input tensor pointer is null");
  }
  return pointer;
}

void *RuntimeModel::outputData() {
  void *pointer = impl_->api.TensorPtr(&impl_->output_tensors[0]);
  if (pointer == nullptr) {
    throw std::runtime_error("output tensor pointer is null");
  }
  return pointer;
}

void RuntimeModel::forward() {
  if (impl_->api.Forward(impl_->model, impl_->input_tensors, impl_->input_count,
                         impl_->output_tensors, impl_->output_count) != 0) {
    throw std::runtime_error("CVI_NN_Forward returned non-zero");
  }
}

}  // namespace nano_armor_vision
