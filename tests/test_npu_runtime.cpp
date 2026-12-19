/**
 * @file test_npu_runtime.cpp
 * @brief RuntimeModel 的宿主回归测试：用伪 libcviruntime.so 走真实 CVI_NN_* ABI，覆盖成功构造/
 *        前向/析构顺序、注册失败的部分句柄清理、缺失符号、张量获取失败、空张量数组、超长 rank、
 *        版本失败、输入/输出契约错误、空张量指针、前向失败与清理失败等路径。
 * @note 测试自身不 dlopen 伪库，只把库路径交给 RuntimeModel，因此 dlclose 卸载可由伪库析构时
 *       写入的 unload 记录观察到。SDK 枚举数值以字面量出现：fp32=0、bf16=3、uint8=7、
 *       rgb-planar=2。
 */
#include "nano_armor_vision/npu_runtime.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace nano_armor_vision;

namespace {

int g_failures = 0;

#define CHECK(condition)                                                \
  do {                                                                  \
    if (!(condition)) {                                                 \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition);  \
      ++g_failures;                                                     \
    }                                                                   \
  } while (false)

const char *g_trace_path = nullptr;

std::vector<std::string> ReadTrace() {
  std::vector<std::string> lines;
  std::ifstream stream(g_trace_path);
  std::string line;
  while (std::getline(stream, line)) {
    if (!line.empty()) {
      lines.push_back(line);
    }
  }
  return lines;
}

void ClearTrace() {
  std::ofstream stream(g_trace_path, std::ios::trunc);
  stream.close();
}

int IndexOf(const std::vector<std::string> &lines, const std::string &needle) {
  for (std::size_t index = 0; index < lines.size(); ++index) {
    if (lines[index] == needle) {
      return static_cast<int>(index);
    }
  }
  return -1;
}

int IndexOfPrefix(const std::vector<std::string> &lines, const std::string &prefix) {
  for (std::size_t index = 0; index < lines.size(); ++index) {
    if (lines[index].rfind(prefix, 0) == 0) {
      return static_cast<int>(index);
    }
  }
  return -1;
}

int CountPrefix(const std::vector<std::string> &lines, const std::string &prefix) {
  int count = 0;
  for (const std::string &line : lines) {
    if (line.rfind(prefix, 0) == 0) {
      ++count;
    }
  }
  return count;
}

// 资源失效路径：模型清理恰好一次，且发生在库句柄关闭之前。
void CheckCleanupThenUnload(const std::vector<std::string> &lines) {
  const int cleanup = IndexOfPrefix(lines, "cleanup:");
  const int unload = IndexOf(lines, "unload");
  CHECK(cleanup >= 0);
  CHECK(unload >= 0);
  CHECK(cleanup < unload);
  CHECK(CountPrefix(lines, "cleanup:") == 1);
}

template <typename Callable>
std::string ExpectThrow(Callable &&callable) {
  try {
    callable();
  } catch (const std::exception &error) {
    return error.what();
  }
  CHECK(false);
  return std::string();
}

void CheckSuccessfulScenario(const char *scenario, int expected_format) {
  ClearTrace();
  {
    RuntimeModel runtime(scenario, MOCK_CVIRUNTIME_PATH);
    CHECK(runtime.registerMs() >= 0.0);
    CHECK(runtime.inputs().size() == 1);
    CHECK(runtime.outputs().size() == 1);
    CHECK(runtime.input().format == expected_format);
    CHECK(runtime.input().count == 921600u);
    CHECK(runtime.output().format == 0);
    CHECK(runtime.output().count == 132300u);
    CHECK(runtime.output().mem_size == 529200u);
    CHECK(runtime.modelVersionMajor() == 1);
    CHECK(runtime.modelVersionMinor() == 2);
    CHECK(runtime.hasModelTarget());
    CHECK(runtime.modelTarget() == "cv181x");
    if (expected_format == 7) {
      CHECK(runtime.input().name_present);
      CHECK(runtime.input().name == "images_raw");
      CHECK(runtime.input().pixel_format == 2);
      CHECK(runtime.input().qscale == 1.0f);
      CHECK(runtime.input().zero_point == 0);
    }
    CHECK(runtime.inputData() != nullptr);
    CHECK(runtime.outputData() != nullptr);
    runtime.forward();
  }

  const std::vector<std::string> lines = ReadTrace();
  const std::string registered = std::string("register:") + scenario;
  CHECK(IndexOf(lines, registered) == 0);
  CHECK(IndexOf(lines, "version") > 0);
  CHECK(IndexOf(lines, "target") > IndexOf(lines, "version"));
  CHECK(IndexOf(lines, "get_tensors") > IndexOf(lines, "target"));
  CHECK(IndexOf(lines, "forward") > IndexOf(lines, "get_tensors"));
  CHECK(IndexOf(lines, "forward") < IndexOfPrefix(lines, "cleanup:"));
  CheckCleanupThenUnload(lines);
}

void testSuccessPaths() {
  CheckSuccessfulScenario("fp32-ok", 0);
  CheckSuccessfulScenario("bf16-ok", 3);
  CheckSuccessfulScenario("u8-ok", 7);
}

void testRegisterFailureCleansPartialHandle() {
  ClearTrace();
  const std::string message =
      ExpectThrow([] { RuntimeModel runtime("register-fail", MOCK_CVIRUNTIME_PATH); });
  CHECK(message.find("CVI_NN_RegisterModel returned 7") != std::string::npos);

  const std::vector<std::string> lines = ReadTrace();
  CHECK(IndexOf(lines, "register:register-fail") == 0);
  const std::string partial_prefix = "register_partial:";
  const int partial_index = IndexOfPrefix(lines, partial_prefix);
  CHECK(partial_index == 1);
  if (partial_index >= 0) {
    const std::string partial_handle = lines[partial_index].substr(partial_prefix.size());
    CHECK(IndexOf(lines, "cleanup:" + partial_handle) == partial_index + 1);
  }
  CheckCleanupThenUnload(lines);
}

void testMissingSymbolClosesLibrary() {
  ClearTrace();
  const std::string message = ExpectThrow(
      [] { RuntimeModel runtime("fp32-ok", MOCK_CVIRUNTIME_INCOMPLETE_PATH); });
  CHECK(message.find("missing symbol CVI_NN_Forward") != std::string::npos);

  const std::vector<std::string> lines = ReadTrace();
  CHECK(IndexOf(lines, "unload") == 0);
  CHECK(IndexOfPrefix(lines, "register:") < 0);
  CHECK(CountPrefix(lines, "cleanup:") == 0);
}

void testConstructorFailuresCleanUp() {
  struct Case {
    const char *scenario;
    const char *expected;
  };
  const Case cases[] = {
      {"get-tensors-fail", "CVI_NN_GetInputOutputTensors failed"},
      {"null-arrays", "null tensor arrays"},
      {"two-inputs", "model must expose exactly one input and one output tensor"},
      {"long-rank", "exceeds CVI_DIM_MAX"},
      {"version-fail", "CVI_NN_GetModelVersion failed"},
      {"bad-input-shape", "input tensor contract violated"},
      {"bad-input-count", "input tensor contract violated"},
      {"bad-input-mem", "input tensor contract violated"},
      {"bad-input-fmt", "input tensor contract violated"},
      {"u8-bad-quant", "input tensor contract violated"},
      {"u8-bad-format", "input tensor contract violated"},
      {"u8-bad-name", "input tensor contract violated"},
      {"bad-output-fmt", "output tensor contract violated"},
      {"bad-output-shape", "output tensor contract violated"},
      {"bad-output-count", "output tensor contract violated"},
      {"bad-output-mem", "output tensor contract violated"},
  };
  for (const Case &entry : cases) {
    ClearTrace();
    const std::string message = ExpectThrow(
        [&entry] { RuntimeModel runtime(entry.scenario, MOCK_CVIRUNTIME_PATH); });
    if (message.find(entry.expected) == std::string::npos) {
      std::printf("FAIL scenario %s: message \"%s\" lacks \"%s\"\n", entry.scenario,
                  message.c_str(), entry.expected);
      ++g_failures;
    }
    const std::vector<std::string> lines = ReadTrace();
    CheckCleanupThenUnload(lines);
  }
}

void testNullTensorPointer() {
  ClearTrace();
  {
    RuntimeModel runtime("null-input-ptr", MOCK_CVIRUNTIME_PATH);
    const std::string message = ExpectThrow([&runtime] { (void)runtime.inputData(); });
    CHECK(message == "input tensor pointer is null");
    CHECK(runtime.outputData() != nullptr);
  }
  CheckCleanupThenUnload(ReadTrace());
}

void testNullOutputPointer() {
  ClearTrace();
  {
    RuntimeModel runtime("null-output-ptr", MOCK_CVIRUNTIME_PATH);
    CHECK(runtime.inputData() != nullptr);
    const std::string message = ExpectThrow([&runtime] { (void)runtime.outputData(); });
    CHECK(message == "output tensor pointer is null");
  }
  CheckCleanupThenUnload(ReadTrace());
}

void testForwardFailureThenDestruct() {
  ClearTrace();
  {
    RuntimeModel runtime("forward-fail", MOCK_CVIRUNTIME_PATH);
    const std::string message = ExpectThrow([&runtime] { runtime.forward(); });
    CHECK(message == "CVI_NN_Forward returned non-zero");
    // 前向失败不结束进程：继续执行到作用域结束，析构仍完成清理。
    CHECK(runtime.output().count == 132300u);
  }
  CheckCleanupThenUnload(ReadTrace());
}

void testCleanupFailureDoesNotThrow() {
  ClearTrace();
  {
    RuntimeModel runtime("cleanup-fail", MOCK_CVIRUNTIME_PATH);
    CHECK(runtime.inputs().size() == 1);
  }
  // 清理返回非零也必须走到 unload，且不传播到调用方。
  CheckCleanupThenUnload(ReadTrace());
}

void testDynamicRoiModelContracts() {
  ClearTrace();
  {
    RuntimeModel roi256("roi256-bf16", MOCK_CVIRUNTIME_PATH);
    CHECK(roi256.input().shape == (std::vector<int64_t>{1, 3, 256, 256}));
    CHECK(roi256.output().shape == (std::vector<int64_t>{1, 21, 1344, 1}));
    CHECK(roi256.output().count == 21u * 1344u);
  }
  CheckCleanupThenUnload(ReadTrace());

  ClearTrace();
  {
    RuntimeModel roi192("roi192-bf16", MOCK_CVIRUNTIME_PATH);
    CHECK(roi192.input().shape == (std::vector<int64_t>{1, 3, 192, 192}));
    CHECK(roi192.output().shape == (std::vector<int64_t>{1, 21, 756, 1}));
  }
  CheckCleanupThenUnload(ReadTrace());

  ClearTrace();
  const std::string bad_msg = ExpectThrow([] {
    RuntimeModel bad("roi256-bad-output-shape", MOCK_CVIRUNTIME_PATH);
  });
  CHECK(bad_msg.find("output tensor contract violated") != std::string::npos);
  CheckCleanupThenUnload(ReadTrace());
}

}  // namespace

int main(int argc, char **argv) {
  g_trace_path = argc > 1 ? argv[1] : "npu_runtime_mock_trace.log";
  setenv("NPU_RUNTIME_MOCK_TRACE", g_trace_path, 1);

  testSuccessPaths();
  testRegisterFailureCleansPartialHandle();
  testMissingSymbolClosesLibrary();
  testConstructorFailuresCleanUp();
  testNullTensorPointer();
  testNullOutputPointer();
  testForwardFailureThenDestruct();
  testCleanupFailureDoesNotThrow();
  testDynamicRoiModelContracts();

  if (g_failures != 0) {
    std::printf("npu runtime: %d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("npu runtime: OK\n");
  return 0;
}
