# Nano Armor Vision

面向 LicheeRV Nano（SG2002 / CV181x）的装甲板 NPU 视觉识别独立 C++17 库与命令行示例。

## 模块结构

- `NanoArmorVision::core`：P6 PPM 严格读取、letterbox 预处理（支持交错 `kRgbPacked` 与连续三平面 `kRgbPlanar` 布局、`ArmorRoiRect` 零拷贝子矩形裁剪与任意 32 倍数输入分辨率，输出 `uint8` / `fp32` / 截断规则 `bf16` LUT 与可选 C906 RVV 0.7 加速）、v8-21 解码与 IoU NMS、`dlopen` 运行时 RAII（`RuntimeModel`）、单模型常驻检测器（`NpuArmorDetector` 与 `InferenceToken`，支持预处理后一致性校验回调）。仅依赖 C++17 标准库、`${CMAKE_DL_LIBS}` 与外部 CVI 运行时头文件。
- `NanoArmorVision::pnp`（`NANO_ARMOR_VISION_WITH_PNP=ON`）：显式相机标定与外参校验、按置信度筛选候选、解析 Eigen 平面 IPPE 四角点 PnP（退化数值情形回退 OpenCV IPPE，`solveArmorCorners`、`selectArmorPose`）。依赖 `Eigen3` 与 `OpenCV`（`core`、`calib3d`）。
- `NanoArmorVision::worker`（`NANO_ARMOR_VISION_WITH_WORKER=ON`）：异步 `VisionWorker`，支持单槽（`pipeline_slots=1`）与双槽（`pipeline_slots=2`）推理/解码分离、外部零拷贝帧直读（`ArmorDirectFrame` 与 Seqlock 撕裂检测）、完成事件唤醒（`waitForCompleted` / `readyForSubmit` / `wakeWaiters`）、可选双模型锁定态动态 ROI 跟踪（`roi_tracker`：全图搜索 + 锁定态小分辨率 ROI 模型与周期全图复核）、最新待处理帧替换、曝光时效过滤及默认关闭的 `defer_decode_until_next_forward` 调度。
- `NanoArmorVision::json`（`NANO_ARMOR_VISION_WITH_JSON=ON`）：基于 `nlohmann_json` 的配置解析与校验（`parseDecodeOptions`、`parseCalibrationConfig`、`parseVisionConfig`、`loadVisionConfigFile`）。

## 依赖环境

基础构建（纯 `core` 或 `core + worker`）：

- C++17 编译器（宿主 GCC/Clang，或 RISC-V 交叉工具链 `riscv64-unknown-linux-musl-g++`）
- `cmake`（>= 3.20）、`ninja-build`（或 `make`）、`python3`（用于头文件拉取脚本及 CLI 端到端测试）

可选组件依赖（以 Ubuntu 22.04 为例）：

- `NANO_ARMOR_VISION_WITH_PNP=ON`：`libeigen3-dev`、`libopencv-dev`
- `NANO_ARMOR_VISION_WITH_JSON=ON`：`nlohmann-json3-dev`

## CMake 构建选项

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `CVI_SDK_INCLUDE_DIR` | 空（支持同名环境变量） | 外部 CVITEK 头文件目录，需含 `cviruntime.h`、`cvitpu_debug.h` |
| `NANO_ARMOR_VISION_WITH_PNP` | `ON` | 启用 OpenCV/Eigen 四角 PnP 与标定校验 |
| `NANO_ARMOR_VISION_WITH_WORKER` | `ON` | 启用异步 `VisionWorker` |
| `NANO_ARMOR_VISION_WITH_JSON` | `ON` | 启用 `nlohmann_json` 配置解析 |
| `NANO_ARMOR_VISION_BUILD_TESTS` | `ON` | 构建宿主 mock 与回归测试 |
| `NANO_ARMOR_VISION_BUILD_EXAMPLES` | `ON` | 构建 `nano_armor_detect` 示例 CLI |
| `NANO_ARMOR_VISION_DEFER_TEST_HOOKS` | `OFF` | 仅用于 `test_defer_decode` 竞争/停机测试钩子，生产构建保持 `OFF` |
| `NANO_ARMOR_VISION_C906_RVV07` | `OFF` | 在 `riscv64-unknown-linux-musl-g++`（`-mcpu=c906fdv`）下启用 RVV 0.7 加速路径 |

## 第三方运行时与模型获取

### 1. CVITEK 运行时头文件与动态库

本仓库不包含 Cvitek 头文件及板端 `libcviruntime.so`。请通过 `-DCVI_SDK_INCLUDE_DIR=<path>` 指定本机 SDK 头文件目录，或运行以下脚本从 `sophgo/tpu-mlir` 提交 `ecc9dd6c32e79517807610c51a9bbfdd66c41029`（`third_party/CV18xx/include`）下载并校验 SHA-256（需遵循上游版权与条款）：

```powershell
python scripts/fetch_cvi_headers.py --output-dir work/cvi-sdk/include
```

校验指纹如下：

- `cviruntime.h`：`2de3d90c64b0e450ddbd7a9b78f0c322dee53d55734e9881c2ffe78eabe9aef1`
- `cvitpu_debug.h`：`7a32bb7298a0ff7998b9e6d08c62ef9539a18838dbf1400fbc8264a63a7be212`

板端运行时通过 `dlopen` 加载 `libcviruntime.so`（默认按动态库搜索路径加载，或由配置 `library_path` 显式指定）。

### 2. 模型来源、转换配方与期望指纹

本仓库不包含 `.onnx` 或 `.cvimodel` 模型权重文件。

- 上游浮点模型：`SZURPVision/26_NNDeployment_Lib_and_Detection_Models`（commit `ccb5dfe09696edeea445ffb8f99adaa7c383ec3a`，MIT License）中的 `Infantry-v8n-fp16-20260726-D1.8w-B16.onnx`（SHA-256：`8b735d0e68faf330e351e353be9f792954512cfaf64f054123c466f755a6fe1e`）。
- 已验证的 `cv181x` 模型期望指纹（用于本地部署核验）：
  - `BF16` native 输入（`infantry_v8n_cv181x_BF16_quantinput.cvimodel`）：`dab544c5f8ff986d2afd937b7b9211ea10e4854546a097d6289d02df6e531d88`（7,664,408 B）
  - 混合 `INT8` Candidate C 策略 1（`infantry_v8n_cv181x_INT8_bf16input_C_p3stem_silu_strategy1.cvimodel`）：`60c11309bf124c8fb978b15dd9fa46c993620c2b0db5b2aa539fd5fc38c8648a`（3,637,520 B）

`scripts/convert_armor_model.py` 提供 `TPU-MLIR` 转换入口：

- `bf16` / `bf16in`：仅需上游 ONNX 与 `TPU-MLIR` 工具链即可执行转换。
- `candidate_c`：除随仓量化表 [candidate_c_qtable.txt](scripts/configs/candidate_c_qtable.txt)（SHA-256 `39b1b3298de392ef2b91e25026ff6e960090db62dfa3ce8c5280e56800087d10`）外，还必须由调用方通过 `--calibration-table` 传入 `cv181x` 校准表。上述 `60c11309...` 参考产物使用 `tpu-mlir v1.30.2-20260831`、策略 `--strategy 1` 及校准表 `ad86f5856ed73d01c3d6686d7132f1de1ebf0355fcc7324193f5c209a78f90a0` 构建。

本地部署时，将 `.cvimodel` 放置到板端目录并核对 `sha256sum`，再通过配置文件 `model_path` 或 CLI `--model` 传入。

## 构建、安装与测试（PowerShell 7 + WSL）

以下示例在当前仓库根目录执行，通过 `wslpath` 动态推导路径并整体引用含空格参数：

### 1. 宿主完整构建、测试与安装

```powershell
$ErrorActionPreference = 'Stop'
$wslRoot = (& wsl.exe -d Ubuntu-22.04 --exec wslpath -a (Get-Location).Path).Trim()
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$wsl = @('-d', 'Ubuntu-22.04', '--cd', $wslRoot, '--exec')

python scripts/fetch_cvi_headers.py --output-dir work/cvi-sdk/include
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& wsl.exe @wsl cmake -S . -B work/build-prod -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DNANO_ARMOR_VISION_WITH_PNP=ON `
  -DNANO_ARMOR_VISION_WITH_WORKER=ON `
  -DNANO_ARMOR_VISION_WITH_JSON=ON `
  -DNANO_ARMOR_VISION_DEFER_TEST_HOOKS=OFF `
  "-DCVI_SDK_INCLUDE_DIR=$wslRoot/work/cvi-sdk/include"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& wsl.exe @wsl cmake --build work/build-prod --parallel 4
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& wsl.exe @wsl ctest --test-dir work/build-prod --output-on-failure
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& wsl.exe @wsl cmake --install work/build-prod --prefix work/install-prefix
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
```

### 2. 纯 Core 构建（关闭 PnP / Worker / JSON）

```powershell
$ErrorActionPreference = 'Stop'
$wslRoot = (& wsl.exe -d Ubuntu-22.04 --exec wslpath -a (Get-Location).Path).Trim()
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$wsl = @('-d', 'Ubuntu-22.04', '--cd', $wslRoot, '--exec')

& wsl.exe @wsl cmake -S . -B work/build-core -G Ninja `
  -DNANO_ARMOR_VISION_WITH_PNP=OFF `
  -DNANO_ARMOR_VISION_WITH_WORKER=OFF `
  -DNANO_ARMOR_VISION_WITH_JSON=OFF `
  "-DCVI_SDK_INCLUDE_DIR=$wslRoot/work/cvi-sdk/include"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& wsl.exe @wsl cmake --build work/build-core --parallel 4
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& wsl.exe @wsl ctest --test-dir work/build-core --output-on-failure
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
```

### 3. RISC-V musl C906 交叉编译（纯 Core + Worker）

使用玄铁 C906 musl 工具链（开启 RVV 0.7）：

```powershell
$ErrorActionPreference = 'Stop'
$wslRoot = (& wsl.exe -d Ubuntu-22.04 --exec wslpath -a (Get-Location).Path).Trim()
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$wsl = @('-d', 'Ubuntu-22.04', '--cd', $wslRoot, '--exec')
$rvCxx = '/path/to/riscv64-unknown-linux-musl-g++'  # 或直接填已在 PATH 中的交叉编译器名

& wsl.exe @wsl cmake -S . -B work/build-rv-core-worker -G Ninja `
  -DCMAKE_SYSTEM_NAME=Linux `
  -DCMAKE_SYSTEM_PROCESSOR=riscv64 `
  "-DCMAKE_CXX_COMPILER=$rvCxx" `
  -DCMAKE_BUILD_TYPE=Release `
  -DNANO_ARMOR_VISION_C906_RVV07=ON `
  -DNANO_ARMOR_VISION_WITH_PNP=OFF `
  -DNANO_ARMOR_VISION_WITH_WORKER=ON `
  -DNANO_ARMOR_VISION_WITH_JSON=OFF `
  -DNANO_ARMOR_VISION_BUILD_TESTS=OFF `
  -DNANO_ARMOR_VISION_BUILD_EXAMPLES=ON `
  "-DCVI_SDK_INCLUDE_DIR=$wslRoot/work/cvi-sdk/include"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& wsl.exe @wsl cmake --build work/build-rv-core-worker --parallel 4
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
```

### 4. 作为外部 CMake 包引用

安装后通过 `CMAKE_PREFIX_PATH` 在外部工程引入（参考 [examples/consumer_cmake](examples/consumer_cmake/CMakeLists.txt)）：

```cmake
find_package(NanoArmorVision CONFIG REQUIRED)
target_link_libraries(your_target PRIVATE NanoArmorVision::nano_armor_vision)
# 或按需分别链接 NanoArmorVision::core / NanoArmorVision::pnp / NanoArmorVision::worker / NanoArmorVision::json
```

## CLI 示例（PPM → JSON）

纯检测模式：

```bash
./nano_armor_detect --image frame.ppm --model model.cvimodel --library /usr/bin/lib/libcviruntime.so --my-color blue
```

完整检测 + PnP 模式（传入标定 JSON）：

```bash
./nano_armor_detect --image frame.ppm --config calibration.json --pretty
```

| 参数 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--image <path>` | 是 | — | 输入 P6 PPM 图像路径 |
| `--model <path>` | 未传 `--config` 时必填 | — | `.cvimodel` 路径（可覆盖 `--config` 内同名字段） |
| `--library <path>` | 否 | `libcviruntime.so` | CVI 运行时动态库路径 |
| `--my-color <val>` | 未传 `--config` 时必填 | — | `0`/`red`（我方红）、`1`/`blue`（我方蓝）、`2`/`both`（保留双方） |
| `--score-threshold <f>` | 否 | `0.5` | 置信度阈值 `[0, 1]` |
| `--nms-threshold <f>` | 否 | `0.2` | IoU NMS 阈值 `[0, 1]` |
| `--config <path>` | 否 | — | 标定与模型 JSON 配置（需启用 JSON/PnP 构建） |
| `--pretty` | 否 | `false` | 缩进格式化 JSON 输出 |

[calibration.example.json](examples/calibration.example.json) 中的尺寸、内参、畸变、装甲板 3D 对象点及 `camera_to_body_*` 外参为占位示例值；实际部署前必须替换为真实相机标定和机械安装参数。`my_color` 与标定几何字段必须显式给出，缺失或非正交配置将被校验拒绝。

## 接口与默认契约

- 预处理输入契约：`1x3xHxW` RGB NCHW（`H/W` 为 32 的正整数倍且 `<= 4096`，输出候选总数须匹配三尺度网格之和，如 `640x480 -> 6300`、`256x256 -> 1344`、`192x192 -> 756`），支持 `ArmorPixelLayout::kRgbPacked`（HWC）、`ArmorPixelLayout::kRgbPlanar`（CHW）与 `ArmorRoiRect` 零拷贝裁切，输出逐字节一致（`uint8` 原始输入校验张量名 `images_raw`、`qscale=1`、`zero_point=0` 与 `CVI_NN_PIXEL_RGB_PLANAR=2`；`bf16` 使用 `float(v)/255` 高 16 位截断 LUT，平面整图及 1:1 平面 ROI 裁切在 C906 RVV 0.7 下均走顺序 `vle8` 查表；`fp32` 归一化到 `[0, 1]`）。`scripts/convert_armor_model.py` 支持 `--input-width` / `--input-height` 导出小分辨率 ROI 模型。
- P6 PPM 解析与元数据：首行 `P6`、整数宽高 `1..4096`、`maxval=255`，`255` 后仅消费单个分隔符（或一组 CRLF）；可选 `#` 头注释支持 `frame_seq=<u64>` 与 `timestamp_us=<u64>`。
- 解码默认阈值：`score_threshold = 0.5`、`nms_threshold = 0.2`，输出角点按左上/左下/右下/右上还原到原图，`armorPlateCornersInProjectOrder` 按 `{1, 0, 3, 2}` 映射为左下/左上/右上/右下项目角点顺序送入 IPPE PnP。
- 异步工作器默认调度：`pipeline_slots = 1`，`defer_decode_until_next_forward = false`（仅 `pipeline_slots = 2` 时允许开启），`roi_tracker.enabled = false`（启用时须配合 `pipeline_slots = 1` 并提供小分辨率 `roi_tracker.model_path`）；当调用方通过 `ArmorDirectFrame` 直读共享内存且校验失败时，工作线程返回瞬态错误 `camera_frame_torn` 且不打断当前 ROI 锁定态。

## 许可与声明

各第三方参考实现与外部头文件版权及许可说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 与 `LICENSES/`。
