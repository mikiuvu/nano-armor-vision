/**
 * @file mock_cviruntime.cpp
 * @brief npu_runtime 宿主测试用的伪 libcviruntime.so：按真实 cviruntime.h ABI 导出 CVI_NN_* 符号，
 *        行为由传入的模型路径（场景名）与 NPU_RUNTIME_MOCK_TRACE 环境变量决定，并把每次调用追加
 *        写入 trace 文件；库被 dlclose 卸载时追加 unload 行，用于验证库句柄确实关闭。
 * @note 场景、张量、输入/输出存储和帧计数按模型句柄独立保存，CleanupModel 释放对应上下文；
 *       TensorPtr 通过 CVI_TENSOR::owner 找到所属上下文。trace 只串行化单行写入，不包裹 SDK
 *       调用。编译宏 MOCK_CVIRUNTIME_OMIT_FORWARD 用于生成缺少 CVI_NN_Forward 的变体。
 */
#include <cstddef>
#include <cstdint>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <string>
#include <utility>

#include "cviruntime.h"
#include "nano_armor_vision/armor_decode.hpp"

namespace {

constexpr std::size_t kImageCount =
    static_cast<std::size_t>(nano_armor_vision::kArmorInputWidth) *
    nano_armor_vision::kArmorInputHeight * 3u;
constexpr std::size_t kOutputCount =
    static_cast<std::size_t>(nano_armor_vision::kArmorFeatureCount) *
    nano_armor_vision::kArmorCandidateCount;

const char *const kUint8InputName = "images_raw";
const char *const kFloatInputName = "images";
const char *const kOutputName = "graph_output_cast_0_Concat_f32";
const char *const kModelTarget = "cv181x";

struct ModelContext {
  explicit ModelContext(std::string value) : scenario(std::move(value)) {}

  std::string scenario;
  CVI_TENSOR input{};
  CVI_TENSOR output{};
  // 输入按最大 dtype 分配并对齐；detector 场景逐元素校验实际写入的平面内存。
  alignas(float) uint8_t input_storage[kImageCount * sizeof(float)]{};
  float output_storage[kOutputCount]{};
  std::size_t frame{0};
  std::size_t forward_calls{0};
};

std::mutex g_trace_mutex;
std::atomic<std::size_t> g_fail_second_forward_calls{0};

void Trace(const char *line) {
  const char *path = std::getenv("NPU_RUNTIME_MOCK_TRACE");
  if (path == nullptr || *path == '\0') {
    return;
  }
  std::lock_guard<std::mutex> lock(g_trace_mutex);
  std::FILE *file = std::fopen(path, "ab");
  if (file == nullptr) {
    return;
  }
  std::fprintf(file, "%s\n", line);
  std::fclose(file);
}

void TraceHandle(const char *label, const void *handle) {
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%s:%p", label, handle);
  Trace(buffer);
}

void SetName(CVI_TENSOR *tensor, const char *name) { tensor->name = const_cast<char *>(name); }

ModelContext *FromHandle(CVI_MODEL_HANDLE model) {
  return static_cast<ModelContext *>(model);
}

ModelContext *FromTensor(CVI_TENSOR *tensor) {
  return tensor == nullptr ? nullptr : static_cast<ModelContext *>(tensor->owner);
}

void ResetTensors(ModelContext &context) {
  std::memset(&context.input, 0, sizeof(context.input));
  std::memset(&context.output, 0, sizeof(context.output));
  context.input.owner = &context;
  context.output.owner = &context;

  SetName(&context.input, kUint8InputName);
  context.input.shape.dim_size = 4;
  context.input.shape.dim[0] = 1;
  context.input.shape.dim[1] = 3;
  context.input.shape.dim[2] = nano_armor_vision::kArmorInputHeight;
  context.input.shape.dim[3] = nano_armor_vision::kArmorInputWidth;
  context.input.fmt = CVI_FMT_UINT8;
  context.input.count = kImageCount;
  context.input.mem_size = kImageCount;
  context.input.qscale = 1.0f;
  context.input.zero_point = 0;
  context.input.pixel_format = CVI_NN_PIXEL_RGB_PLANAR;

  SetName(&context.output, kOutputName);
  context.output.shape.dim_size = 4;
  context.output.shape.dim[0] = 1;
  context.output.shape.dim[1] = nano_armor_vision::kArmorFeatureCount;
  context.output.shape.dim[2] = nano_armor_vision::kArmorCandidateCount;
  context.output.shape.dim[3] = 1;
  context.output.fmt = CVI_FMT_FP32;
  context.output.count = kOutputCount;
  context.output.mem_size = kOutputCount * sizeof(float);
  context.output.qscale = 1.0f;
}

constexpr int MockExpectedCandidates(int width, int height) {
  return (width / 8) * (height / 8) + (width / 16) * (height / 16) +
         (width / 32) * (height / 32);
}

void ConfigureDynamicShape(ModelContext &context, int width, int height, CVI_FMT fmt) {
  const std::size_t in_count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3u;
  const int candidates = MockExpectedCandidates(width, height);
  const std::size_t out_count =
      static_cast<std::size_t>(nano_armor_vision::kArmorFeatureCount) *
      static_cast<std::size_t>(candidates);
  SetName(&context.input, fmt == CVI_FMT_UINT8 ? kUint8InputName : kFloatInputName);
  context.input.shape.dim[2] = height;
  context.input.shape.dim[3] = width;
  context.input.fmt = fmt;
  context.input.count = in_count;
  context.input.mem_size = in_count * (fmt == CVI_FMT_FP32 ? sizeof(float)
                                                           : (fmt == CVI_FMT_BF16 ? sizeof(uint16_t)
                                                                                  : sizeof(uint8_t)));
  context.input.pixel_format =
      fmt == CVI_FMT_UINT8 ? CVI_NN_PIXEL_RGB_PLANAR : CVI_NN_PIXEL_TENSOR;

  context.output.shape.dim[2] = candidates;
  context.output.count = out_count;
  context.output.mem_size = out_count * sizeof(float);
}

void ApplyScenario(ModelContext &context) {
  const std::string &scenario = context.scenario;
  if (scenario == "fp32-ok" || scenario == "detector-fp32") {
    SetName(&context.input, kFloatInputName);
    context.input.fmt = CVI_FMT_FP32;
    context.input.mem_size = kImageCount * sizeof(float);
    context.input.pixel_format = CVI_NN_PIXEL_TENSOR;
  } else if (scenario == "bf16-ok" || scenario == "detector-bf16") {
    SetName(&context.input, kFloatInputName);
    context.input.fmt = CVI_FMT_BF16;
    context.input.mem_size = kImageCount * sizeof(uint16_t);
    context.input.pixel_format = CVI_NN_PIXEL_TENSOR;
  } else if (scenario == "roi256-bf16" || scenario.rfind("roi256-tensor-file:", 0) == 0) {
    ConfigureDynamicShape(context, 256, 256, CVI_FMT_BF16);
  } else if (scenario == "roi192-bf16") {
    ConfigureDynamicShape(context, 192, 192, CVI_FMT_BF16);
  } else if (scenario == "roi256-bad-output-shape") {
    ConfigureDynamicShape(context, 256, 256, CVI_FMT_BF16);
    context.output.shape.dim[2] = nano_armor_vision::kArmorCandidateCount;
    context.output.count = kOutputCount;
    context.output.mem_size = kOutputCount * sizeof(float);
  } else if (scenario == "u8-bad-quant") {
    context.input.qscale = 0.5f;
  } else if (scenario == "u8-bad-format") {
    context.input.pixel_format = CVI_NN_PIXEL_BGR_PLANAR;
  } else if (scenario == "u8-bad-name") {
    SetName(&context.input, kFloatInputName);
  } else if (scenario == "bad-input-count") {
    context.input.count = kImageCount - 1;
  } else if (scenario == "bad-input-shape") {
    context.input.shape.dim[2] = nano_armor_vision::kArmorInputHeight + 1;
  } else if (scenario == "bad-input-mem") {
    context.input.mem_size = kImageCount - 1;
  } else if (scenario == "bad-input-fmt") {
    context.input.fmt = CVI_FMT_INT16;
    context.input.mem_size = kImageCount * sizeof(uint16_t);
  } else if (scenario == "long-rank") {
    context.input.shape.dim_size = CVI_DIM_MAX + 1;
  } else if (scenario == "bad-output-fmt") {
    context.output.fmt = CVI_FMT_BF16;
  } else if (scenario == "bad-output-shape") {
    context.output.shape.dim[2] = nano_armor_vision::kArmorCandidateCount + 1;
  } else if (scenario == "bad-output-count") {
    context.output.count = kOutputCount - 1;
  } else if (scenario == "bad-output-mem") {
    context.output.mem_size = kOutputCount * sizeof(float) - sizeof(float);
  }
}

#ifndef MOCK_CVIRUNTIME_OMIT_FORWARD
// 独立测试图：首帧 640x480 的 RGB 模式；后续帧 320x160 常量色，放大两倍并上下各填充 80 行。
// 不调用生产预处理/LUT，直接检查全部 3*480*640 个输入元素。
bool CheckDetectorInput(const ModelContext &context) {
  constexpr std::size_t plane = 640u * 480u;
  constexpr uint8_t colors[3] = {17, 89, 203};
  for (std::size_t c = 0; c < 3; ++c) {
    for (std::size_t y = 0; y < 480; ++y) {
      for (std::size_t x = 0; x < 640; ++x) {
        const uint8_t pixel = context.frame == 0
            ? static_cast<uint8_t>((x + 3 * y + 71 * c) % 256)
            : (y < 80 || y >= 400 ? 124 : colors[c]);
        const std::size_t i = c * plane + y * 640 + x;
        if (context.input.fmt == CVI_FMT_UINT8) {
          if (context.input_storage[i] != pixel) return false;
        } else {
          const float expected = static_cast<float>(pixel) / 255.0f;
          if (context.input.fmt == CVI_FMT_FP32) {
            float actual;
            std::memcpy(&actual, context.input_storage + i * sizeof(float),
                        sizeof(actual));
            if (actual != expected) return false;
          } else {
            uint32_t bits;
            uint16_t actual;
            std::memcpy(&bits, &expected, sizeof(bits));
            std::memcpy(&actual, context.input_storage + i * sizeof(uint16_t),
                        sizeof(actual));
            if (actual != static_cast<uint16_t>(bits >> 16)) return false;
          }
        }
      }
    }
  }
  Trace("input_verified:921600");
  return true;
}

void SetDetectorOutput(ModelContext &context) {
  std::memset(context.output_storage, 0, sizeof(context.output_storage));
  // 两个互不重叠的候选：蓝色英雄、红色三号；四点保持 LT/LB/RB/RT 原始顺序。
  const float points[2][8] = {{40, 100, 40, 140, 100, 140, 100, 100},
                             {300, 200, 300, 240, 360, 240, 360, 200}};
  for (std::size_t i = 0; i < 2; ++i) {
    context.output_storage[i * 6300 + i] = 1.0f;
    const std::size_t class_id = i == 0 ? 1 : 3;
    context.output_storage[(4 + class_id) * 6300 + i] =
        (i == 0 ? 0.9f : 0.8f) + (context.frame == 0 ? 0.0f : 0.05f);
    for (std::size_t p = 0; p < 8; ++p) {
      context.output_storage[(13 + p) * 6300 + i] = points[i][p];
    }
  }
}
#endif

}  // namespace

CVI_RC CVI_NN_RegisterModel(const char *model_file, CVI_MODEL_HANDLE *model) {
  const std::string scenario =
      model_file == nullptr ? std::string() : std::string(model_file);
  Trace(("register:" + scenario).c_str());
  auto *context = new (std::nothrow) ModelContext(scenario);
  if (context == nullptr) return 1;
  if (scenario == "register-fail") {
    // 注册失败但仍给出部分句柄：调用方必须在关闭库句柄前清理它。
    if (model != nullptr) {
      *model = static_cast<CVI_MODEL_HANDLE>(context);
      TraceHandle("register_partial", context);
    } else {
      delete context;
    }
    return 7;
  }
  ResetTensors(*context);
  ApplyScenario(*context);
  if (model != nullptr) {
    *model = static_cast<CVI_MODEL_HANDLE>(context);
  } else {
    delete context;
    return 1;
  }
  return 0;
}

CVI_RC CVI_NN_CleanupModel(CVI_MODEL_HANDLE model) {
  TraceHandle("cleanup", model);
  auto *context = FromHandle(model);
  if (context == nullptr) return 3;
  const CVI_RC result = context->scenario == "cleanup-fail" ? 3 : 0;
  delete context;
  return result;
}

CVI_RC CVI_NN_GetModelVersion(CVI_MODEL_HANDLE model, int32_t *major, int32_t *minor) {
  const auto *context = FromHandle(model);
  Trace("version");
  if (context == nullptr || context->scenario == "version-fail") {
    return 4;
  }
  if (major != nullptr) {
    *major = 1;
  }
  if (minor != nullptr) {
    *minor = 2;
  }
  return 0;
}

const char *CVI_NN_GetModelTarget(CVI_MODEL_HANDLE model) {
  const auto *context = FromHandle(model);
  Trace("target");
  return context == nullptr || context->scenario == "null-target"
             ? nullptr
             : kModelTarget;
}

CVI_RC CVI_NN_GetInputOutputTensors(CVI_MODEL_HANDLE model, CVI_TENSOR **inputs,
                                    int32_t *input_num, CVI_TENSOR **outputs,
                                    int32_t *output_num) {
  auto *context = FromHandle(model);
  Trace("get_tensors");
  if (context == nullptr || context->scenario == "get-tensors-fail") {
    return 5;
  }
  if (context->scenario == "null-arrays") {
    // rc 为 0 且计数为 1，但张量数组为空指针。
    *inputs = nullptr;
    *outputs = nullptr;
    *input_num = 1;
    *output_num = 1;
    return 0;
  }
  if (context->scenario == "two-inputs") {
    // 张量数组数量不是 1：调用方必须在解引用前拒绝。
    *inputs = &context->input;
    *outputs = &context->output;
    *input_num = 2;
    *output_num = 1;
    return 0;
  }
  *inputs = &context->input;
  *outputs = &context->output;
  *input_num = 1;
  *output_num = 1;
  return 0;
}

#ifndef MOCK_CVIRUNTIME_OMIT_FORWARD
CVI_RC CVI_NN_Forward(CVI_MODEL_HANDLE model, CVI_TENSOR inputs[], int32_t input_num,
                      CVI_TENSOR outputs[], int32_t output_num) {
  auto *context = FromHandle(model);
  Trace("forward");
  if (context == nullptr) return 9;
  ++context->forward_calls;
  const bool fail_second =
      context->scenario.rfind("tensor-file-fail-second:", 0) == 0;
  if (fail_second &&
      g_fail_second_forward_calls.fetch_add(1, std::memory_order_relaxed) + 1 == 2)
    return 8;
  const bool is_roi256_file =
      context->scenario.rfind("roi256-tensor-file:", 0) == 0;
  if (context->scenario.rfind("tensor-file:", 0) == 0 || fail_second || is_roi256_file) {
    // 张量句柄仍按真实 ABI 核对；输入内容由调用方决定，本场景不做像素校验。
    if (inputs != &context->input || outputs != &context->output ||
        input_num != 1 || output_num != 1) {
      Trace("input_mismatch");
      return 9;
    }
    const char *prefix =
        is_roi256_file ? "roi256-tensor-file:"
                       : (fail_second ? "tensor-file-fail-second:" : "tensor-file:");
    const std::string path = context->scenario.substr(std::strlen(prefix));
    if (path.empty() || path.front() != '/') return 10;
    std::FILE *file = std::fopen(path.c_str(), "rb");
    if (file == nullptr) return 10;
    const std::size_t expected_bytes = context->output.mem_size;
    const std::size_t bytes =
        std::fread(context->output_storage, 1, expected_bytes, file);
    const int trailing = std::fgetc(file);
    const bool valid = bytes == expected_bytes && trailing == EOF &&
                       !std::ferror(file);
    const int closed = std::fclose(file);
    return valid && closed == 0 ? 0 : 10;
  }
  if (context->scenario == "roi256-bf16" || context->scenario == "roi192-bf16") {
    if (inputs != &context->input || outputs != &context->output ||
        input_num != 1 || output_num != 1) {
      Trace("input_mismatch");
      return 9;
    }
    const std::size_t candidates = static_cast<std::size_t>(context->output.shape.dim[2]);
    std::memset(context->output_storage, 0, context->output.mem_size);
    const bool is_256 = context->scenario == "roi256-bf16";
    const float pts[8] = {is_256 ? 98.0f : 66.0f,  is_256 ? 108.0f : 76.0f,
                          is_256 ? 98.0f : 66.0f,  is_256 ? 148.0f : 116.0f,
                          is_256 ? 158.0f : 126.0f, is_256 ? 148.0f : 116.0f,
                          is_256 ? 158.0f : 126.0f, is_256 ? 108.0f : 76.0f};
    const std::size_t color_id = is_256 ? 0u : 1u;
    const std::size_t class_id = is_256 ? 1u : 3u;
    context->output_storage[color_id * candidates + 0] = 1.0f;
    context->output_storage[(4u + class_id) * candidates + 0] = is_256 ? 0.92f : 0.88f;
    for (std::size_t p = 0; p < 8; ++p) {
      context->output_storage[(13u + p) * candidates + 0] = pts[p];
    }
    ++context->frame;
    return 0;
  }
  if (context->scenario.rfind("detector-", 0) == 0) {
    if (inputs != &context->input || outputs != &context->output ||
        input_num != 1 || output_num != 1 || !CheckDetectorInput(*context)) {
      Trace("input_mismatch");
      return 9;
    }
    if (context->scenario == "detector-forward-fail") return 8;
    SetDetectorOutput(*context);
    ++context->frame;
  }
  return context->scenario == "forward-fail" ? 1 : 0;
}
#endif

void *CVI_NN_TensorPtr(CVI_TENSOR *tensor) {
  auto *context = FromTensor(tensor);
  Trace("tensor_ptr");
  if (context == nullptr) return nullptr;
  if (context->scenario == "null-input-ptr" && tensor == &context->input) {
    return nullptr;
  }
  if (context->scenario == "null-output-ptr" && tensor == &context->output) {
    return nullptr;
  }
  if (tensor == &context->output) return context->output_storage;
  if (tensor == &context->input) return context->input_storage;
  return nullptr;
}

__attribute__((destructor)) void MockCviRuntimeUnload() { Trace("unload"); }
