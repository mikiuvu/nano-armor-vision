# 第三方许可与来源说明

本仓库源码由 `mikiuvu/drone-lab`（commit `58a5ea4c1659cc9b677a688a8e1ee4a6eb4569e3`）中的视觉识别与 NPU 推理模块独立整理而来。原仓根目录未附带开源许可证文件，本仓库自有代码同样不附加全局开源许可证。

以下第三方参考实现与外部组件保留各自原有许可及来源说明：

## 1. SZURPVision / 26_NNDeployment_Lib_and_Detection_Models

- 来源仓库：`https://github.com/SZURPVision/26_NNDeployment_Lib_and_Detection_Models`
- 固定提交：`ccb5dfe09696edeea445ffb8f99adaa7c383ec3a`
- 许可证：MIT License（`Copyright (c) 2026 SZURPVision`），完整正文见 [SZURPVision-MIT.txt](LICENSES/SZURPVision-MIT.txt)
- 涉及内容：
  - `include/nano_armor_vision/armor_decode.hpp` 与 `src/armor_decode.cpp` 中的 letterbox 预处理契约（640×480、居中灰度 124 填充、归一化）、v8-21 输出张量特征布局与后处理解码契约（参考上游 `network_preprocess.cpp` 与 `network_postprocess.cpp`）。
  - 外部获取的浮点 ONNX 模型 `Infantry-v8n-fp16-20260726-D1.8w-B16.onnx`（SHA-256 `8b735d0e68faf330e351e353be9f792954512cfaf64f054123c466f755a6fe1e`）及测试视频 `armor_plates.mp4`（SHA-256 `a1e2f8ba8aeed2843bd5e6b6aa6f75aab7089eb061dc8baf0eee2c904c4e8c1d`）。

## 2. chenjunnn / rm_auto_aim

- 来源仓库：`https://github.com/chenjunnn/rm_auto_aim`
- 固定提交：`f244d0e296327d73171311ec50bf5f88856077b1`
- 涉及文件：`armor_detector/src/pnp_solver.cpp`
- 许可证：MIT License（`Copyright (c) 2022 ChenJun`），完整正文见 [chenjunnn-rm_auto_aim-MIT.txt](LICENSES/chenjunnn-rm_auto_aim-MIT.txt)
- 涉及内容：`src/armor_pnp.cpp` 中基于 `cv::SOLVEPNP_IPPE` 的双解正深度与最小重投影误差筛选逻辑。

## 3. CVITEK / TPU-MLIR 运行时头文件（不随仓分发）

- 来源仓库：`https://github.com/sophgo/tpu-mlir`
- 固定提交：`ecc9dd6c32e79517807610c51a9bbfdd66c41029`（`third_party/CV18xx/include`）
- 头文件版权声明：`cviruntime.h` 含 `Copyright (C) Cvitek Co., Ltd. 2019-2020. All rights reserved.`，随附头文件未包含明确的开源许可证声明。
- 分发方式：本仓库不复制这些头文件或 `libcviruntime.so`。用户需通过 `-DCVI_SDK_INCLUDE_DIR=<path>` 自行提供，或使用 `scripts/fetch_cvi_headers.py` 按固定 SHA-256 下载校验后在遵守上游条款的前提下使用。

## 4. 构建与可选外部库

`Eigen3`、`OpenCV` 与 `nlohmann_json` 均通过系统 CMake `find_package` 外部链接，不随本仓库源码分发。
