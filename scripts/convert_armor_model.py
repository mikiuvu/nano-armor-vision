#!/usr/bin/env python3
"""@file convert_armor_model.py
@brief 通用的装甲板视觉模型 ONNX -> CV181x (.cvimodel) TPU-MLIR 转换与量化校准脚本。
@note 既向后兼容上游固定 commit 的 Infantry-v8n 配方（省略 --onnx-path 时自动拉取并校验），
      也支持任意自定义装甲板 ONNX 模型：
      - 自动解析 ONNX 输入/输出尺寸与输入张量名，不再强制校验上游 SHA-256；
      - 支持 bf16 / bf16in / int8（可选混合精度 --qtable）/ candidate_c 四种转换模式；
      - 支持直接复用 --calibration-table、从 --calibration-npz-dir 校准，或直接传入
        --calibration-images（图片目录或视频文件）自动按 NanoArmorVision 契约生成校准集并运行 run_calibration；
      - 自动从生成的 MLIR 导出算子名清单（*_mlir_ops.txt），并在部署前校验 qtable 节点是否匹配。

常用示例（在已安装 tpu-mlir 的 WSL / Linux 环境中执行）：
  1) 自定义 ONNX 首次上机验证（强烈推荐先跑 bf16in 核对精度）：
     python3 scripts/convert_armor_model.py \
       --onnx-path my_armor_v8n.onnx \
       --variant bf16in \
       --tpu-mlir-bin ~/tpumlir-venv/bin \
       --work-dir work/my-armor-bf16

  2) 仅做 model_transform 并导出 MLIR 算子清单，方便编写自定义混合精度 qtable：
     python3 scripts/convert_armor_model.py \
       --onnx-path my_armor_v8n.onnx \
       --stop-after transform \
       --tpu-mlir-bin ~/tpumlir-venv/bin \
       --work-dir work/my-armor-ops

  3) 用实拍图片目录（或视频）自动校准并转混合精度 INT8（默认开启 --quant_input）：
     python3 scripts/convert_armor_model.py \
       --onnx-path my_armor_v8n.onnx \
       --variant int8 \
       --calibration-images /path/to/real_camera_frames \
       --calibration-count 64 \
       --qtable my_armor_qtable.txt \
       --strategy 1 \
       --tpu-mlir-bin ~/tpumlir-venv/bin \
       --work-dir work/my-armor-int8

  4) 向后兼容原上游 Infantry-v8n 配方：
     python3 scripts/convert_armor_model.py \
       --variant candidate_c \
       --calibration-table infantry_v8n_cv181x_cali_table \
       --strategy 1 \
       --tpu-mlir-bin ~/tpumlir-venv/bin
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any
import urllib.request

UPSTREAM_COMMIT = "ccb5dfe09696edeea445ffb8f99adaa7c383ec3a"
UPSTREAM_RAW = (
    "https://raw.githubusercontent.com/SZURPVision/"
    f"26_NNDeployment_Lib_and_Detection_Models/{UPSTREAM_COMMIT}"
)
ONNX_NAME = "Infantry-v8n-fp16-20260726-D1.8w-B16.onnx"
ONNX_URL = f"{UPSTREAM_RAW}/%E6%89%80%E6%9C%89%E6%A8%A1%E5%9E%8B/onnx/{ONNX_NAME}"
ONNX_SHA256 = "8b735d0e68faf330e351e353be9f792954512cfaf64f054123c466f755a6fe1e"

DEFAULT_QTABLE = Path(__file__).resolve().parent / "configs" / "candidate_c_qtable.txt"
EXPECTED_QTABLE_SHA256 = "39b1b3298de392ef2b91e25026ff6e960090db62dfa3ce8c5280e56800087d10"
GRID_INIT_NAME = "/model.22/Constant_15_output_0"
STRIDE_INIT_NAME = "/model.22/Constant_16_output_0"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".pgm", ".tif", ".tiff", ".webp"
}
VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mkv", ".mov", ".m4v", ".webm", ".flv", ".ts"
}
VALID_QTABLE_MODES = {
    "BF16", "F16", "F32", "INT8", "INT4", "W8F16", "W8BF16", "W4F16", "W4BF16"
}


def sanitize_model_name(raw: str) -> str:
    """将任意文件名/模型名规范化为 MLIR 与 TPU-MLIR 安全的标识符。"""
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", raw).strip("_")
    cleaned = re.sub(r"_+", "_", cleaned)
    if not cleaned:
        return "custom_armor_model"
    if cleaned[0].isdigit():
        cleaned = f"model_{cleaned}"
    return cleaned


def calc_expected_candidates(width: int, height: int) -> int | None:
    """计算三尺度（stride 8/16/32）YOLO 检测头候选总数；宽高非 32 倍数时返回 None。"""
    if width <= 0 or height <= 0 or width % 32 != 0 or height % 32 != 0:
        return None
    return (
        (width // 8) * (height // 8)
        + (width // 16) * (height // 16)
        + (width // 32) * (height // 32)
    )


def build_detect_grid_and_stride(width: int, height: int):
    import numpy as np

    xs_list = []
    ys_list = []
    stride_list = []
    for stride in (8, 16, 32):
        gw = width // stride
        gh = height // stride
        gx, gy = np.meshgrid(
            np.arange(gw, dtype=np.float32),
            np.arange(gh, dtype=np.float32),
        )
        xs_list.append(gx.reshape(-1))
        ys_list.append(gy.reshape(-1))
        stride_list.append(np.full(gw * gh, float(stride), dtype=np.float32))
    grid = np.stack([np.concatenate(xs_list), np.concatenate(ys_list)], axis=0)
    strides = np.concatenate(stride_list).reshape(1, -1)
    return grid, strides


def inspect_onnx(onnx_path: Path) -> dict[str, Any] | None:
    """读取 ONNX 的输入/输出名称与张量形状；未安装 onnx 包时返回 None。"""
    try:
        import onnx
    except ImportError:
        return None

    model = onnx.load(str(onnx_path), load_external_data=False)

    def parse_shape(value_info) -> list[int | None]:
        dims: list[int | None] = []
        tensor_type = value_info.type.tensor_type
        if tensor_type.HasField("shape"):
            for dim in tensor_type.shape.dim:
                if dim.HasField("dim_value") and dim.dim_value > 0:
                    dims.append(int(dim.dim_value))
                else:
                    dims.append(None)
        return dims

    initializer_names = {init.name for init in model.graph.initializer}
    graph_inputs = [
        inp for inp in model.graph.input if inp.name not in initializer_names
    ]
    if not graph_inputs:
        graph_inputs = list(model.graph.input)

    inputs = [
        {"name": inp.name, "shape": parse_shape(inp)} for inp in graph_inputs
    ]
    outputs = [
        {"name": out.name, "shape": parse_shape(out)} for out in model.graph.output
    ]
    opsets = [
        {"domain": op.domain or "ai.onnx", "version": int(op.version)}
        for op in model.opset_import
    ]
    return {
        "ir_version": int(model.ir_version),
        "opsets": opsets,
        "inputs": inputs,
        "outputs": outputs,
    }


def rewrite_onnx_for_input_size(
    src_onnx: Path,
    dst_onnx: Path,
    width: int,
    height: int,
    orig_width: int = 640,
    orig_height: int = 480,
    grid_init_name: str = GRID_INIT_NAME,
    stride_init_name: str = STRIDE_INIT_NAME,
    input_name: str | None = None,
) -> Path:
    """重写带有静态 Detect grid/stride 常量的 YOLOv8 ONNX 输入分辨率。"""
    import numpy as np
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(src_onnx))
    ref_grid, ref_strides = build_detect_grid_and_stride(orig_width, orig_height)
    new_grid, new_strides = build_detect_grid_and_stride(width, height)
    orig_candidates = int(ref_strides.shape[1])
    expected_candidates = int(new_strides.shape[1])

    replaced_grid = False
    replaced_stride = False
    for idx, init in enumerate(model.graph.initializer):
        if init.name == grid_init_name:
            orig = numpy_helper.to_array(init)
            if orig.shape != (2, orig_candidates) or not np.array_equal(
                orig, ref_grid.astype(orig.dtype)
            ):
                raise RuntimeError(
                    f"unexpected {grid_init_name} layout in {src_onnx.name} "
                    f"(shape={orig.shape}, expected=(2, {orig_candidates}))"
                )
            model.graph.initializer[idx].CopyFrom(
                numpy_helper.from_array(new_grid.astype(orig.dtype), name=init.name)
            )
            replaced_grid = True
        elif init.name == stride_init_name:
            orig = numpy_helper.to_array(init)
            if orig.shape != (1, orig_candidates) or not np.array_equal(
                orig, ref_strides.astype(orig.dtype)
            ):
                raise RuntimeError(
                    f"unexpected {stride_init_name} layout in {src_onnx.name} "
                    f"(shape={orig.shape}, expected=(1, {orig_candidates}))"
                )
            model.graph.initializer[idx].CopyFrom(
                numpy_helper.from_array(new_strides.astype(orig.dtype), name=init.name)
            )
            replaced_stride = True

    if not (replaced_grid and replaced_stride):
        raise RuntimeError(
            f"failed to locate Detect grid/stride initializers "
            f"({grid_init_name}, {stride_init_name}) in {src_onnx.name}. "
            f"对于自研模型，推荐直接在 PyTorch/Ultralytics 导出 ONNX 时指定目标 imgsz=({height}, {width})，"
            f"或在确认节点名后通过 --grid-init-name / --stride-init-name 指定。"
        )

    initializer_names = {init.name for init in model.graph.initializer}
    graph_inputs = [
        inp for inp in model.graph.input if inp.name not in initializer_names
    ]
    if not graph_inputs:
        graph_inputs = list(model.graph.input)
    target_inp = None
    if input_name is not None:
        for inp in graph_inputs:
            if inp.name == input_name:
                target_inp = inp
                break
        if target_inp is None:
            raise RuntimeError(
                f"在 {src_onnx.name} 中找不到指定输入张量 {input_name!r}，可用输入为："
                + ", ".join(inp.name for inp in graph_inputs)
            )
    else:
        if len(graph_inputs) != 1:
            raise RuntimeError(
                f"{src_onnx.name} 包含多个输入（{', '.join(inp.name for inp in graph_inputs)}），"
                "请显式传入 --input-name 指定图像输入张量。"
            )
        target_inp = graph_inputs[0]

    inp_dims = target_inp.type.tensor_type.shape.dim
    if len(inp_dims) != 4:
        raise RuntimeError(
            f"输入张量 {target_inp.name!r} 维度数为 {len(inp_dims)}（期望 4D NCHW），无法自动重写尺寸。"
        )
    inp_dims[2].dim_value = height
    inp_dims[3].dim_value = width
    for output in model.graph.output:
        out_dims = output.type.tensor_type.shape.dim
        if len(out_dims) >= 3 and out_dims[2].dim_value == orig_candidates:
            out_dims[2].dim_value = expected_candidates
    del model.graph.value_info[:]
    onnx.save(model, str(dst_onnx))
    return dst_onnx


def stage_local_file(src: Path, work_dir: Path, filename: str) -> str:
    dst = work_dir / filename
    if src.resolve() != dst.resolve():
        shutil.copyfile(src, dst)
    return filename


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_onnx(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and sha256_file(dest) == ONNX_SHA256:
        return dest
    request = urllib.request.Request(
        ONNX_URL, headers={"User-Agent": "nano-armor-vision/0.2"}
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        dest.write_bytes(response.read())
    actual = sha256_file(dest)
    if actual != ONNX_SHA256:
        raise RuntimeError(f"{dest.name} SHA-256 mismatch: {actual} != {ONNX_SHA256}")
    return dest


def run_cmd(argv: list[str], cwd: Path, dry_run: bool = False) -> None:
    prefix = "[dry-run] + " if dry_run else "+ "
    print(prefix + shlex.join(argv), flush=True)
    if not dry_run:
        subprocess.run(argv, cwd=cwd, check=True)


def resolve_tpu_mlir_bin(explicit: Path | None, dry_run: bool = False) -> Path:
    """定位 TPU-MLIR 的 bin 目录：优先显式参数，其次环境变量 TPU_MLIR_BIN，最后 PATH。"""
    if explicit is not None:
        return explicit.resolve()
    env_bin = os.environ.get("TPU_MLIR_BIN")
    if env_bin:
        return Path(env_bin).expanduser().resolve()
    which_transform = shutil.which("model_transform")
    if which_transform:
        return Path(which_transform).resolve().parent
    if dry_run:
        return Path("<tpu-mlir-bin>")
    raise SystemExit(
        "未找到 TPU-MLIR 工具链（model_transform）。请传入 --tpu-mlir-bin <dir>、"
        "设置环境变量 TPU_MLIR_BIN，或先激活安装有 tpu-mlir 的虚拟环境。"
    )


def select_evenly_spaced_indices(total: int, max_count: int) -> list[int]:
    """在 [0, total) 范围内确定性地等距选取最多 max_count 个唯一索引。"""
    if total <= 0 or max_count <= 0:
        return []
    count = min(total, max_count)
    if count == total:
        return list(range(total))
    return [((2 * i + 1) * total) // (2 * count) for i in range(count)]


def letterbox_rgb_nchw(
    image_bgr,
    target_w: int,
    target_h: int,
    pad_value: int = 124,
    color_order: str = "rgb",
    pixel_norm: str = "0_1",
):
    """按 NanoArmorVision 契约执行等比 letterbox、通道排列与归一化，返回 (1, 3, H, W) float32。"""
    import cv2
    import numpy as np

    orig_h, orig_w = image_bgr.shape[:2]
    scale = min(target_w / orig_w, target_h / orig_h)
    resized_w = max(1, min(target_w, int(round(orig_w * scale))))
    resized_h = max(1, min(target_h, int(round(orig_h * scale))))
    if resized_w == orig_w and resized_h == orig_h:
        resized = image_bgr
    else:
        resized = cv2.resize(
            image_bgr, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR
        )
    canvas = np.full((target_h, target_w, 3), pad_value, dtype=np.uint8)
    pad_x = (target_w - resized_w) // 2
    pad_y = (target_h - resized_h) // 2
    canvas[pad_y : pad_y + resized_h, pad_x : pad_x + resized_w] = resized

    if color_order == "rgb":
        ordered = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    elif color_order == "bgr":
        ordered = canvas
    else:
        raise ValueError(f"unsupported color_order: {color_order}")

    tensor = ordered.astype(np.float32)
    if pixel_norm == "0_1":
        tensor /= 255.0
    elif pixel_norm != "0_255":
        raise ValueError(f"unsupported pixel_norm: {pixel_norm}")

    return np.ascontiguousarray(np.transpose(tensor, (2, 0, 1))[None, ...])


def _read_bgr_image(path: Path):
    import cv2
    import numpy as np

    raw = np.fromfile(str(path), dtype=np.uint8)
    if raw.size == 0:
        return None
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def prepare_calibration_npz(
    source: Path,
    out_dir: Path,
    input_name: str,
    width: int,
    height: int,
    max_count: int,
    pad_value: int = 124,
    color_order: str = "rgb",
    pixel_norm: str = "0_1",
) -> dict[str, Any]:
    """从图片目录或视频文件生成 TPU-MLIR run_calibration 所需的 .npz 校准集。"""
    import cv2
    import numpy as np

    if max_count <= 0:
        raise ValueError("--calibration-count 必须为正整数")

    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.npz"):
        stale.unlink()

    samples: list[dict[str, Any]] = []
    source_kind = ""

    if source.is_dir():
        source_kind = "image_dir"
        candidates = sorted(
            (
                p
                for p in source.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            ),
            key=lambda p: p.relative_to(source).as_posix(),
        )
        if not candidates:
            raise SystemExit(
                f"校准图片目录中未找到支持的图片文件（{', '.join(sorted(IMAGE_EXTENSIONS))}）：{source}"
            )
        indices = select_evenly_spaced_indices(len(candidates), max_count)
        for sample_idx, file_idx in enumerate(indices):
            img_path = candidates[file_idx]
            bgr = _read_bgr_image(img_path)
            if bgr is None:
                raise SystemExit(f"无法解码校准图片：{img_path}")
            tensor = letterbox_rgb_nchw(
                bgr,
                width,
                height,
                pad_value=pad_value,
                color_order=color_order,
                pixel_norm=pixel_norm,
            )
            npz_path = out_dir / f"sample_{sample_idx:04d}.npz"
            np.savez(npz_path, **{input_name: tensor})
            samples.append(
                {
                    "npz": npz_path.name,
                    "source": img_path.relative_to(source).as_posix(),
                    "orig_shape": [int(bgr.shape[1]), int(bgr.shape[0])],
                }
            )
    elif source.is_file():
        if source.suffix.lower() == ".npz":
            raise SystemExit(
                f"单个 .npz 文件不能传给 --calibration-images：{source}；"
                "请将 .npz 放在目录中并通过 --calibration-npz-dir <目录> 传入。"
            )
        if source.suffix.lower() in IMAGE_EXTENSIONS:
            source_kind = "single_image"
            bgr = _read_bgr_image(source)
            if bgr is None:
                raise SystemExit(f"无法解码校准图片：{source}")
            tensor = letterbox_rgb_nchw(
                bgr,
                width,
                height,
                pad_value=pad_value,
                color_order=color_order,
                pixel_norm=pixel_norm,
            )
            npz_path = out_dir / "sample_0000.npz"
            np.savez(npz_path, **{input_name: tensor})
            samples.append(
                {
                    "npz": npz_path.name,
                    "source": source.name,
                    "orig_shape": [int(bgr.shape[1]), int(bgr.shape[0])],
                }
            )
        else:
            source_kind = "video"
            cap = cv2.VideoCapture(str(source))
            if not cap.isOpened():
                raise SystemExit(f"无法打开校准视频文件：{source}")
            try:
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if frame_count <= 0:
                    # 某些编码器未在头部写入总帧数时先顺序计数
                    frame_count = 0
                    while True:
                        ok, _ = cap.read()
                        if not ok:
                            break
                        frame_count += 1
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                if frame_count <= 0:
                    raise SystemExit(f"校准视频中未能读取到任何帧：{source}")
                selected_frames = set(
                    select_evenly_spaced_indices(frame_count, max_count)
                )
                last_frame = max(selected_frames)
                sample_idx = 0
                for frame_idx in range(last_frame + 1):
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if frame_idx not in selected_frames:
                        continue
                    tensor = letterbox_rgb_nchw(
                        frame,
                        width,
                        height,
                        pad_value=pad_value,
                        color_order=color_order,
                        pixel_norm=pixel_norm,
                    )
                    npz_path = out_dir / f"sample_{sample_idx:04d}_f{frame_idx:06d}.npz"
                    np.savez(npz_path, **{input_name: tensor})
                    samples.append(
                        {
                            "npz": npz_path.name,
                            "frame_index": frame_idx,
                            "orig_shape": [int(frame.shape[1]), int(frame.shape[0])],
                        }
                    )
                    sample_idx += 1
            finally:
                cap.release()
    else:
        raise SystemExit(f"校准数据源不存在：{source}")

    if not samples:
        raise SystemExit(f"未能从 {source} 生成任何有效的校准 .npz 样本")

    manifest = {
        "source": str(source),
        "source_kind": source_kind,
        "input_name": input_name,
        "input_width": width,
        "input_height": height,
        "pad_value": pad_value,
        "color_order": color_order,
        "pixel_norm": pixel_norm,
        "count": len(samples),
        "samples": samples,
    }
    manifest_path = out_dir / "calibration_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def parse_mlir_locs(mlir_text: str) -> dict[str, list[str]]:
    """解析 MLIR 文件末尾的 #locN = loc(...) 定义，返回 loc_id -> 算子名列表。"""
    loc_map: dict[str, list[str]] = {}
    for match in re.finditer(r"^(#loc\d+)\s*=\s*loc\((.+)\)\s*$", mlir_text, re.M):
        loc_id = match.group(1)
        body = match.group(2).strip()
        names = re.findall(r'"([^"]+)"', body)
        if names:
            loc_map[loc_id] = names
    return loc_map


def extract_mlir_ops(mlir_path: Path) -> tuple[list[dict[str, str]], set[str]]:
    """从 top MLIR 中提取可量化算子顺序表与全部 loc 名称集合。"""
    text = mlir_path.read_text(encoding="utf-8", errors="replace")
    loc_map = parse_mlir_locs(text)
    all_loc_names: set[str] = set()
    for names in loc_map.values():
        all_loc_names.update(names)

    ops: list[dict[str, str]] = []
    op_re = re.compile(
        r'^\s*%[A-Za-z0-9_]+\s*=\s*"(top\.[^"]+)"\([^)]*\).*?->\s*(.+?)\s+loc\(([^)]+)\)\s*$'
    )
    skip_types = {"top.None", "top.Weight", "top.Input"}
    for line in text.splitlines():
        m = op_re.match(line)
        if not m:
            continue
        op_type = m.group(1)
        if op_type in skip_types:
            continue
        out_type = m.group(2).strip()
        loc_ref = m.group(3).strip()
        if loc_ref in loc_map:
            names = loc_map[loc_ref]
        else:
            names = re.findall(r'"([^"]+)"', loc_ref)
        if not names:
            continue
        all_loc_names.update(names)
        ops.append(
            {
                "op_type": op_type,
                "op_name": names[0],
                "all_names": ", ".join(names),
                "output_type": out_type,
            }
        )
    return ops, all_loc_names


def write_mlir_ops_report(mlir_path: Path, report_path: Path) -> tuple[int, set[str]]:
    """导出人类可读的 MLIR 算子清单，方便直接复制节点名编写混合精度 qtable。"""
    ops, all_loc_names = extract_mlir_ops(mlir_path)
    lines = [
        f"# MLIR quantizable ops extracted from: {mlir_path.name}",
        "# 编写混合精度 qtable 时，可将下列 op_name 复制到 qtable.txt，格式为：<op_name> BF16",
        "# 经验提示：CV181x 装甲板模型常见敏感层为首层 Conv、检测头尾部 Conv/Reshape/Concat/Sigmoid 及关键 SiLU 分支。",
        f"# Total ops: {len(ops)}",
        "# index\top_type\top_name\toutput_type",
    ]
    for idx, item in enumerate(ops):
        lines.append(
            f"{idx:04d}\t{item['op_type']}\t{item['op_name']}\t{item['output_type']}"
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(ops), all_loc_names


def parse_qtable(qtable_path: Path) -> list[tuple[str, str]]:
    """解析 qtable 文件，返回 [(op_name, quantize_mode), ...]。"""
    entries: list[tuple[str, str]] = []
    for lineno, raw_line in enumerate(
        qtable_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) < 2:
            raise SystemExit(
                f"qtable 格式错误（{qtable_path}:{lineno}）：每行须为 '<op_name> <quantize_mode>'，实际为：{raw_line!r}"
            )
        op_name, mode = parts[0], parts[1].upper()
        if mode not in VALID_QTABLE_MODES:
            print(
                f"[warn] qtable 第 {lineno} 行使用了非常见量化模式 '{parts[1]}'（节点：{op_name}）",
                file=sys.stderr,
            )
        entries.append((op_name, parts[1]))
    return entries


def validate_qtable_against_mlir(
    qtable_path: Path,
    mlir_paths: list[Path],
    ops_report_path: Path | None = None,
    require_all_matched: bool = True,
) -> dict[str, Any]:
    """对照 MLIR（含可选 origin.mlir）检查 qtable 算子名匹配情况，默认禁止存在未命中节点。"""
    entries = parse_qtable(qtable_path)
    known_names: set[str] = set()
    for path in mlir_paths:
        if path.is_file():
            _, names = extract_mlir_ops(path)
            known_names.update(names)

    matched = [op for op, _ in entries if op in known_names]
    unmatched = [op for op, _ in entries if op not in known_names]
    if entries and known_names and unmatched:
        hint = (
            f"请查看自动导出的算子清单：{ops_report_path}"
            if ops_report_path is not None
            else "请检查生成目录中的 *_mlir_ops.txt"
        )
        preview = ", ".join(unmatched[:6]) + (" ..." if len(unmatched) > 6 else "")
        if require_all_matched or not matched:
            raise SystemExit(
                f"qtable（{qtable_path}）共 {len(entries)} 项，命中 {len(matched)} 项，"
                f"存在 {len(unmatched)} 个未在当前模型 MLIR 中找到的算子名：{preview}。\n"
                f"{hint}（如确认部分算子在融合前存在并希望放行，可加 --allow-unmatched-qtable）"
            )
        print(
            f"[warn] qtable 共 {len(entries)} 项，命中 {len(matched)} 项，未在 MLIR 中找到 {len(unmatched)} 项：{preview}",
            file=sys.stderr,
        )
    return {
        "total_entries": len(entries),
        "matched_count": len(matched),
        "unmatched_ops": unmatched,
    }


def validate_nano_armor_output_contract(
    onnx_meta: dict[str, Any] | None,
    expected_candidates: int | None,
    allow_custom_output: bool = False,
) -> dict[str, Any] | None:
    """前置核验 ONNX 输出是否符合 NanoArmorVision 默认 v8-21（1x21xN 或 1x21xNx1）契约。"""
    if not onnx_meta or not onnx_meta.get("outputs"):
        return None
    outputs = onnx_meta["outputs"]
    issues: list[str] = []
    if len(outputs) != 1:
        issues.append(f"输出张量数量为 {len(outputs)}（NanoArmorVision 默认解码器期望单输出 1x21xN）")
    else:
        shape = outputs[0]["shape"]
        if len(shape) not in (3, 4):
            issues.append(f"输出维度为 {shape}（期望 3D [1, 21, N] 或 4D [1, 21, N, 1]）")
        else:
            if shape[0] not in (None, 1):
                issues.append(f"输出 batch 维为 {shape[0]}（期望 1）")
            if shape[1] not in (None, 21):
                issues.append(f"输出特征维为 {shape[1]}（NanoArmorVision v8-21 契约固定要求 21 通道）")
            if (
                expected_candidates is not None
                and shape[2] is not None
                and shape[2] != expected_candidates
            ):
                issues.append(
                    f"输出候选数为 {shape[2]}，与输入尺寸三尺度期望候选数 {expected_candidates} 不一致"
                )
            if len(shape) == 4 and shape[3] not in (None, 1):
                issues.append(f"输出第 4 维为 {shape[3]}（期望 1）")

    if issues:
        detail = "；".join(issues)
        if allow_custom_output:
            print(
                f"[warn] ONNX 输出与 NanoArmorVision 默认 v8-21 契约不一致（已通过 --allow-custom-output 放行）：{detail}",
                file=sys.stderr,
            )
            return {"matches_v8_21": False, "issues": issues}
        raise SystemExit(
            f"ONNX 输出不符合 NanoArmorVision 默认 v8-21 运行时契约：{detail}。\n"
            "若你的自研模型采用了自定义检测头/通道数并计划同步修改 C++ 解码器，请追加 --allow-custom-output 放行转换。"
        )
    return {"matches_v8_21": True, "issues": []}


def collect_model_tool_info(
    tpu_mlir_bin: Path, model_path: Path, work_dir: Path
) -> str | None:
    """若同目录存在 model_tool，则采集 cvimodel 元信息并保存为 .info.txt。"""
    model_tool = tpu_mlir_bin / "model_tool"
    if not model_tool.is_file():
        return None
    proc = subprocess.run(
        [str(model_tool), "--info", str(model_path)],
        cwd=work_dir,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return None
    info_path = model_path.with_suffix(".info.txt")
    info_path.write_text(proc.stdout, encoding="utf-8")
    return str(info_path)


def build_output_model_name(
    model_prefix: str,
    chip: str,
    variant: str,
    quant_input: bool,
    has_qtable: bool,
    strategy: int,
    explicit_output: Path | None,
) -> Path:
    if explicit_output is not None:
        return explicit_output
    if variant == "bf16":
        base = f"{model_prefix}_{chip}_BF16"
        if quant_input:
            base += "_quantinput"
    elif variant == "bf16in":
        base = f"{model_prefix}_{chip}_BF16_quantinput" if quant_input else f"{model_prefix}_{chip}_BF16"
    elif variant == "candidate_c":
        base = f"{model_prefix}_{chip}_INT8"
        if quant_input:
            base += "_bf16input"
        base += "_C_p3stem_silu"
    else:  # int8
        base = f"{model_prefix}_{chip}_INT8"
        if quant_input:
            base += "_bf16input"
        if has_qtable:
            base += "_mixed"
    if strategy != 0:
        base += f"_strategy{strategy}"
    return Path(base + ".cvimodel")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--variant",
        choices=("bf16", "bf16in", "int8", "candidate_c"),
        default="bf16in",
        help=(
            "bf16=FP32输入BF16；bf16in=native BF16输入（默认，自研模型首次上机首选）；"
            "int8=通用INT8（默认--quant_input，可配--qtable做混合精度）；"
            "candidate_c=原上游Infantry-v8n混合INT8预设"
        ),
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("work/model-convert"),
        help="中间产物与输出 .cvimodel 的工作目录",
    )
    parser.add_argument(
        "--onnx-path",
        type=Path,
        default=None,
        help="本地自定义 ONNX 路径（省略时自动拉取并校验上游参考模型 Infantry-v8n）",
    )
    parser.add_argument(
        "--expected-onnx-sha256",
        type=str,
        default=None,
        help="可选：显式指定期望的 ONNX SHA-256 指纹用于发布冻结校验",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="自定义 MLIR 与输出模型前缀（省略时自动按 ONNX 文件名推导；上游模式默认 infantry_v8n）",
    )
    parser.add_argument(
        "--output-model",
        type=Path,
        default=None,
        help="可选：显式指定输出 .cvimodel 文件名或完整路径",
    )
    parser.add_argument(
        "--tpu-mlir-bin",
        type=Path,
        default=None,
        help="含 model_transform/run_calibration/model_deploy 的 bin 目录（省略时自动从 TPU_MLIR_BIN 或 PATH 查找）",
    )
    parser.add_argument(
        "--chip",
        type=str,
        default="cv181x",
        help="TPU-MLIR 目标芯片，LicheeRV Nano / SG2002 为 cv181x",
    )
    parser.add_argument(
        "--strategy",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="model_deploy 层调度搜索策略（--shape_secs_search_strategy，建议对比 0/1）",
    )

    quant_in_group = parser.add_mutually_exclusive_group()
    quant_in_group.add_argument(
        "--quant-input",
        dest="quant_input_override",
        action="store_true",
        default=None,
        help="强制开启 model_deploy --quant_input（native BF16 输入，配合 NanoArmorVision LUT 预处理）",
    )
    quant_in_group.add_argument(
        "--no-quant-input",
        dest="quant_input_override",
        action="store_false",
        help="强制关闭 --quant_input（保留模型内 FP32 输入）",
    )

    cali_group = parser.add_mutually_exclusive_group()
    cali_group.add_argument(
        "--calibration-table",
        type=Path,
        default=None,
        help="INT8 已有校准表路径（直接复用，跳过 run_calibration）",
    )
    cali_group.add_argument(
        "--calibration-npz-dir",
        type=Path,
        default=None,
        help="已有校准 .npz 样本目录（自动调用 run_calibration 生成校准表）",
    )
    cali_group.add_argument(
        "--calibration-images",
        type=Path,
        default=None,
        help="校准图片目录或视频文件（自动按 NanoArmorVision letterbox 预处理生成 .npz 并运行 run_calibration）",
    )

    parser.add_argument(
        "--calibration-count",
        type=int,
        default=64,
        help="从图片目录/视频采样及传入 run_calibration 的样本数量（默认 64）",
    )
    parser.add_argument(
        "--cali-method",
        type=str,
        default="kl",
        help="run_calibration 校准算法（默认 kl，可选 max/percentile9999/mse 等）",
    )
    parser.add_argument(
        "--pad-value",
        type=int,
        default=124,
        help="生成校准 .npz 时的 letterbox 填充灰度值（默认 124，与 NanoArmorVision 一致）",
    )
    parser.add_argument(
        "--color-order",
        choices=("rgb", "bgr"),
        default="rgb",
        help="生成校准 .npz 时的输入通道顺序（默认 rgb，与 NanoArmorVision 一致）",
    )
    parser.add_argument(
        "--pixel-norm",
        choices=("0_1", "0_255"),
        default="0_1",
        help="生成校准 .npz 时的像素归一化（默认 0_1 即除以 255）",
    )
    parser.add_argument(
        "--qtable",
        type=Path,
        default=None,
        help="可选：混合精度量化表文件（每行 '<op_name> BF16'）；candidate_c 在上游模式下默认使用内置表",
    )
    parser.add_argument(
        "--allow-unmatched-qtable",
        "--skip-qtable-check",
        dest="allow_unmatched_qtable",
        action="store_true",
        help="允许自定义 qtable 中存在部分未在 MLIR 中命中的算子名（默认要求全部命中；0 命中仍拦截）",
    )
    parser.add_argument(
        "--allow-custom-output",
        action="store_true",
        help="放行非 NanoArmorVision 默认 v8-21（1x21xN）输出形状的自定义 ONNX 模型",
    )

    parser.add_argument(
        "--input-width",
        type=int,
        default=None,
        help="模型输入宽 px（省略时自动从 ONNX 静态输入形状读取；须与 --input-height 成对指定）",
    )
    parser.add_argument(
        "--input-height",
        type=int,
        default=None,
        help="模型输入高 px（省略时自动从 ONNX 静态输入形状读取；须与 --input-width 成对指定）",
    )
    parser.add_argument(
        "--input-name",
        type=str,
        default=None,
        help="可选：覆盖自动检测到的 ONNX 输入张量名（用于生成校准 .npz 的键名，默认 images）",
    )
    parser.add_argument(
        "--input-types",
        type=str,
        default="float32",
        help="传入 model_transform --input_types（默认 float32）",
    )
    parser.add_argument(
        "--allow-non-multiple-32",
        action="store_true",
        help="允许非 32 倍数的输入宽高（注意：NanoArmorVision 默认解码器仍要求宽高为 32 倍数）",
    )
    parser.add_argument(
        "--rewrite-detect-grid",
        action="store_true",
        help="当目标尺寸与静态 ONNX 尺寸不同时，尝试重写 Detect 头常量 grid/stride（仅适用类似 Infantry-v8n 的静态头）",
    )
    parser.add_argument(
        "--grid-init-name",
        type=str,
        default=GRID_INIT_NAME,
        help=f"--rewrite-detect-grid 时替换的 grid initializer 名称（默认 {GRID_INIT_NAME}）",
    )
    parser.add_argument(
        "--stride-init-name",
        type=str,
        default=STRIDE_INIT_NAME,
        help=f"--rewrite-detect-grid 时替换的 stride initializer 名称（默认 {STRIDE_INIT_NAME}）",
    )
    parser.add_argument(
        "--stop-after",
        choices=("transform", "calibrate", "deploy"),
        default="deploy",
        help="阶段控制：transform=只转 MLIR 并导出算子清单；calibrate=校准完成后停止；deploy=全流程部署（默认）",
    )
    parser.add_argument(
        "--extra-transform-arg",
        action="append",
        default=[],
        help="可重复：透传给 model_transform 的额外参数（如 --extra-transform-arg=--debug）",
    )
    parser.add_argument(
        "--extra-deploy-arg",
        action="append",
        default=[],
        help="可重复：透传给 model_deploy 的额外参数（如 --extra-deploy-arg=--debug）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅解析参数并打印将要执行的 TPU-MLIR 命令，不实际运行转换",
    )
    return parser


def resolve_input_dimensions(
    args: argparse.Namespace,
    onnx_meta: dict[str, Any] | None,
    is_upstream: bool,
) -> tuple[int, int, int | None, int | None, int, str]:
    """解析最终 (width, height)、ONNX 原生静态 (orig_width, orig_height)、通道数与输入名。"""
    if (args.input_width is None) != (args.input_height is None):
        raise SystemExit("--input-width 和 --input-height 必须同时指定或同时省略")

    orig_w: int | None = None
    orig_h: int | None = None
    orig_c: int = 3
    detected_input_name: str | None = None
    if onnx_meta and onnx_meta["inputs"]:
        selected_input = onnx_meta["inputs"][0]
        if args.input_name:
            matched_input = next(
                (item for item in onnx_meta["inputs"] if item["name"] == args.input_name),
                None,
            )
            if matched_input is None:
                available = ", ".join(item["name"] for item in onnx_meta["inputs"])
                raise SystemExit(
                    f"指定的 --input-name {args.input_name!r} 在 ONNX 输入中不存在；可用输入为：{available}"
                )
            selected_input = matched_input
        detected_input_name = selected_input["name"]
        shape = selected_input["shape"]
        if len(shape) == 4:
            if shape[1] is not None:
                orig_c = int(shape[1])
                if orig_c != 3:
                    print(
                        f"[warn] ONNX 输入通道数 C={orig_c}（非 3 通道 RGB），请确认预处理与解码契约。",
                        file=sys.stderr,
                    )
            orig_h = shape[2]
            orig_w = shape[3]
    elif args.input_name:
        detected_input_name = args.input_name
    elif is_upstream:
        detected_input_name = "images"
    elif args.calibration_images is not None:
        raise SystemExit(
            "当前 Python 未安装 onnx 包，无法自动识别自定义 ONNX 的输入张量名；"
            "使用 --calibration-images 时请显式传入 --input-name <输入名>（例如 --input-name images）。"
        )
    else:
        detected_input_name = "images"

    if args.input_width is not None and args.input_height is not None:
        width, height = args.input_width, args.input_height
    elif orig_w is not None and orig_h is not None:
        width, height = orig_w, orig_h
    elif is_upstream:
        width, height = 640, 480
        orig_w = orig_w or 640
        orig_h = orig_h or 480
    else:
        raise SystemExit(
            "无法自动确定输入分辨率（ONNX 含动态高宽或当前 Python 未安装 onnx 包）。"
            "请显式传入 --input-width 和 --input-height。"
        )

    if width < 32 or height < 32 or width > 4096 or height > 4096:
        raise SystemExit(f"输入宽高须在 [32, 4096] 范围内，当前为 {width}x{height}")
    if not args.allow_non_multiple_32 and (width % 32 != 0 or height % 32 != 0):
        raise SystemExit(
            f"输入宽高须为 32 的倍数（当前为 {width}x{height}），以匹配 NanoArmorVision；"
            "如确需实验非 32 倍数尺寸可加 --allow-non-multiple-32。"
        )
    return width, height, orig_w, orig_h, orig_c, args.input_name or detected_input_name


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.pad_value < 0 or args.pad_value > 255:
        parser.error("--pad-value 必须在 0..255 之间")
    if args.calibration_count <= 0:
        parser.error("--calibration-count 必须为正整数")

    needs_calibration = (
        args.variant in ("int8", "candidate_c") and args.stop_after in ("calibrate", "deploy")
    ) or args.stop_after == "calibrate"
    has_calibration_source = any(
        src is not None
        for src in (
            args.calibration_table,
            args.calibration_npz_dir,
            args.calibration_images,
        )
    )
    if needs_calibration and not has_calibration_source:
        parser.error(
            f"{args.variant} / --stop-after {args.stop_after} 需要提供校准来源（三选一）："
            "--calibration-table <表>、--calibration-npz-dir <npz目录> 或 --calibration-images <图片目录/视频>"
        )
    if args.qtable is not None and args.variant in ("bf16", "bf16in"):
        parser.error("--qtable 仅适用于 int8 / candidate_c 混合精度模式，请将 --variant 改为 int8")
    if (
        has_calibration_source
        and args.variant in ("bf16", "bf16in")
        and args.stop_after == "deploy"
    ):
        print(
            "[warn] 当前为 BF16 部署模式，不需要校准表/校准集，已忽略校准参数。",
            file=sys.stderr,
        )

    work_dir = args.work_dir.resolve()
    if not args.dry_run:
        work_dir.mkdir(parents=True, exist_ok=True)

    using_upstream_fetch = args.onnx_path is None
    if using_upstream_fetch:
        onnx_path = (
            (work_dir / ONNX_NAME)
            if args.dry_run
            else fetch_onnx(work_dir / ONNX_NAME)
        )
        onnx_sha = (
            sha256_file(onnx_path)
            if onnx_path.is_file()
            else ONNX_SHA256
        )
    else:
        onnx_path = args.onnx_path.resolve()
        if not onnx_path.is_file():
            raise SystemExit(f"找不到 ONNX 文件：{onnx_path}")
        onnx_sha = sha256_file(onnx_path)

    expected_sha = (
        args.expected_onnx_sha256.lower()
        if args.expected_onnx_sha256
        else (ONNX_SHA256 if using_upstream_fetch else None)
    )
    if expected_sha is not None and onnx_sha != expected_sha:
        raise SystemExit(
            f"ONNX SHA-256 校验失败：{onnx_path}\n"
            f"  actual:   {onnx_sha}\n"
            f"  expected: {expected_sha}"
        )

    is_upstream_model = using_upstream_fetch or (onnx_sha == ONNX_SHA256)
    onnx_meta = inspect_onnx(onnx_path) if onnx_path.is_file() else None
    width, height, orig_w, orig_h, input_channels, input_name = resolve_input_dimensions(
        args, onnx_meta, is_upstream_model
    )
    if args.calibration_images is not None and input_channels != 3:
        raise SystemExit(
            f"--calibration-images 仅支持 3 通道彩图模型，当前 ONNX 输入通道数为 {input_channels}；"
            "请自行生成 .npz 后使用 --calibration-npz-dir。"
        )

    # 解析模型前缀名（兼容原上游 infantry_v8n[_roiWxH] 命名）
    size_changed = (
        orig_w is not None
        and orig_h is not None
        and (width != orig_w or height != orig_h)
    )
    if args.model_name:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", args.model_name):
            raise SystemExit(
                f"--model-name 须为字母或下划线开头的字母/数字/下划线标识符，实际为：{args.model_name!r}"
            )
        model_prefix = args.model_name
    elif is_upstream_model:
        is_default_upstream_size = width == 640 and height == 480
        size_tag = "" if is_default_upstream_size else f"_roi{width}x{height}"
        model_prefix = f"infantry_v8n{size_tag}"
    else:
        base_stem = sanitize_model_name(onnx_path.stem)
        size_tag = f"_{width}x{height}" if size_changed else ""
        model_prefix = f"{base_stem}{size_tag}"

    # 判断是否需要重写静态 ONNX 尺寸
    model_onnx = onnx_path
    rewrote_onnx = False
    if size_changed:
        if is_upstream_model or args.rewrite_detect_grid:
            rewritten_path = work_dir / f"{model_prefix}.onnx"
            if not args.dry_run:
                model_onnx = rewrite_onnx_for_input_size(
                    onnx_path,
                    rewritten_path,
                    width,
                    height,
                    orig_width=orig_w or 640,
                    orig_height=orig_h or 480,
                    grid_init_name=args.grid_init_name,
                    stride_init_name=args.stride_init_name,
                    input_name=input_name,
                )
            else:
                model_onnx = rewritten_path
            rewrote_onnx = True
        else:
            raise SystemExit(
                f"自定义 ONNX 的静态输入尺寸为 {orig_w}x{orig_h}，与请求尺寸 {width}x{height} 不一致。\n"
                "建议方案：\n"
                "  1) 省略 --input-width / --input-height，直接按 ONNX 原生尺寸转换；\n"
                "  2) 在训练/导出框架中以目标分辨率重新导出静态 ONNX（最推荐）；\n"
                "  3) 若你的 Detect 头与 Infantry-v8n 一样使用常量 grid/stride，可追加 --rewrite-detect-grid。"
            )

    # 前置检查输出张量是否匹配 NanoArmorVision v8-21 契约（若刚刚重写了 ONNX，则按重写后检查）
    effective_onnx_meta = (
        inspect_onnx(model_onnx)
        if (rewrote_onnx and not args.dry_run and model_onnx.is_file())
        else onnx_meta
    )
    output_contract_check = (
        None
        if (rewrote_onnx and args.dry_run)
        else validate_nano_armor_output_contract(
            effective_onnx_meta,
            calc_expected_candidates(width, height),
            allow_custom_output=args.allow_custom_output,
        )
    )

    # 校验 candidate_c 与自定义模型的 qtable 搭配，防止误套上游节点名或内置表被篡改
    qtable_path: Path | None = None
    using_builtin_qtable = False
    if args.qtable is not None:
        qtable_path = args.qtable.resolve()
        if not qtable_path.is_file():
            raise SystemExit(f"找不到量化表文件：{qtable_path}")
    elif args.variant == "candidate_c":
        if is_upstream_model:
            qtable_path = DEFAULT_QTABLE.resolve()
            if not qtable_path.is_file():
                raise SystemExit(f"找不到内置量化表：{qtable_path}")
            actual_qtable_sha = sha256_file(qtable_path)
            if actual_qtable_sha != EXPECTED_QTABLE_SHA256:
                raise SystemExit(
                    f"内置 candidate_c 量化表 SHA-256 校验失败：{qtable_path}\n"
                    f"  actual:   {actual_qtable_sha}\n"
                    f"  expected: {EXPECTED_QTABLE_SHA256}"
                )
            using_builtin_qtable = True
        else:
            raise SystemExit(
                "自定义模型不能自动套用上游 Infantry-v8n 的 candidate_c_qtable.txt（算子名不通用）。\n"
                "请改用 --variant int8（纯 INT8），或先运行 --stop-after transform 查看 *_mlir_ops.txt "
                "编写你自己的混合精度表后通过 --qtable <file> 传入。"
            )

    # 解析 quant_input 开关
    if args.quant_input_override is not None:
        quant_input = args.quant_input_override
    else:
        quant_input = args.variant in ("bf16in", "int8", "candidate_c")

    tpu_mlir_bin = resolve_tpu_mlir_bin(args.tpu_mlir_bin, dry_run=args.dry_run)
    model_transform = str(tpu_mlir_bin / "model_transform")
    run_calibration = str(tpu_mlir_bin / "run_calibration")
    model_deploy = str(tpu_mlir_bin / "model_deploy")

    if not args.dry_run:
        required_tools = [("model_transform", tpu_mlir_bin / "model_transform")]
        if needs_calibration and args.calibration_table is None:
            required_tools.append(("run_calibration", tpu_mlir_bin / "run_calibration"))
        if args.stop_after == "deploy":
            required_tools.append(("model_deploy", tpu_mlir_bin / "model_deploy"))
        missing_tools = [name for name, p in required_tools if not p.is_file()]
        if missing_tools:
            raise SystemExit(
                f"在 {tpu_mlir_bin} 中未找到必需的 TPU-MLIR 工具：{', '.join(missing_tools)}"
            )

    # 1) model_transform: ONNX -> top MLIR（将 ONNX 暂存到 work_dir 避免路径含空格导致 TPU-MLIR 子命令异常）
    if rewrote_onnx:
        model_def_arg = model_onnx.name
    elif args.dry_run:
        model_def_arg = f"{model_prefix}_input.onnx" if model_onnx.parent != work_dir else model_onnx.name
    else:
        model_def_arg = (
            model_onnx.name
            if model_onnx.parent == work_dir and " " not in model_onnx.name
            else stage_local_file(model_onnx, work_dir, f"{model_prefix}_input.onnx")
        )

    mlir = f"{model_prefix}.mlir"
    mlir_path = work_dir / mlir
    origin_mlir_path = work_dir / f"{model_prefix}_origin.mlir"
    transform_cmd = [
        model_transform,
        "--model_name", model_prefix,
        "--model_def", model_def_arg,
        "--input_shapes", f"[[1,{input_channels},{height},{width}]]",
        "--input_types", args.input_types,
        "--mlir", mlir,
        *args.extra_transform_arg,
    ]
    run_cmd(transform_cmd, work_dir, dry_run=args.dry_run)

    ops_report_path = work_dir / f"{model_prefix}_mlir_ops.txt"
    mlir_op_count: int | None = None
    if not args.dry_run and mlir_path.is_file():
        mlir_op_count, _ = write_mlir_ops_report(mlir_path, ops_report_path)

    if args.stop_after == "transform":
        summary = {
            "stage": "transform",
            "dry_run": args.dry_run,
            "model_prefix": model_prefix,
            "onnx_path": str(onnx_path),
            "onnx_sha256": onnx_sha,
            "rewrote_onnx": rewrote_onnx,
            "input_name": input_name,
            "input_width": width,
            "input_height": height,
            "expected_candidates": calc_expected_candidates(width, height),
            "onnx_outputs": effective_onnx_meta["outputs"] if effective_onnx_meta else None,
        "output_contract_check": output_contract_check,
            "mlir": str(mlir_path),
            "mlir_ops_report": str(ops_report_path) if mlir_op_count is not None else None,
            "mlir_op_count": mlir_op_count,
        }
        if not args.dry_run:
            (work_dir / f"{model_prefix}_convert_report.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    # 2) 可选校准：准备 calibration table
    cali_arg: str | None = None
    cali_table_path: Path | None = None
    cali_dataset_manifest: dict[str, Any] | None = None

    if needs_calibration:
        if args.calibration_table is not None:
            src_cali = args.calibration_table.resolve()
            if not src_cali.is_file():
                raise SystemExit(f"找不到校准表文件：{src_cali}")
            cali_arg = (
                f"{model_prefix}_{args.chip}_cali_table"
                if args.dry_run
                else stage_local_file(src_cali, work_dir, f"{model_prefix}_{args.chip}_cali_table")
            )
            cali_table_path = work_dir / cali_arg
        else:
            if args.calibration_images is not None:
                src_media = args.calibration_images.resolve()
                if not src_media.exists():
                    raise SystemExit(f"校准图片目录/视频不存在：{src_media}")
                npz_dir = work_dir / f"{model_prefix}_calibration_npz"
                if args.dry_run:
                    actual_cali_num = args.calibration_count
                else:
                    cali_dataset_manifest = prepare_calibration_npz(
                        src_media,
                        npz_dir,
                        input_name=input_name,
                        width=width,
                        height=height,
                        max_count=args.calibration_count,
                        pad_value=args.pad_value,
                        color_order=args.color_order,
                        pixel_norm=args.pixel_norm,
                    )
                    actual_cali_num = int(cali_dataset_manifest["count"])
            else:
                assert args.calibration_npz_dir is not None
                npz_dir = args.calibration_npz_dir.resolve()
                if not npz_dir.is_dir():
                    raise SystemExit(f"校准 .npz 目录不存在：{npz_dir}")
                npz_files = sorted(npz_dir.glob("*.npz"))
                if not npz_files and not args.dry_run:
                    raise SystemExit(f"目录中未找到任何 .npz 文件：{npz_dir}")
                actual_cali_num = (
                    min(args.calibration_count, len(npz_files))
                    if npz_files
                    else args.calibration_count
                )

            cali_arg = f"{model_prefix}_{args.chip}_cali_table"
            cali_table_path = work_dir / cali_arg
            try:
                dataset_arg = npz_dir.relative_to(work_dir).as_posix()
            except ValueError:
                dataset_arg = str(npz_dir)
            cali_cmd = [
                run_calibration,
                mlir,
                "--dataset", dataset_arg,
                "--input_num", str(actual_cali_num),
                "--chip", args.chip,
                "--cali_method", args.cali_method,
                "-o", cali_arg,
            ]
            run_cmd(cali_cmd, work_dir, dry_run=args.dry_run)

    if args.stop_after == "calibrate":
        summary = {
            "stage": "calibrate",
            "dry_run": args.dry_run,
            "model_prefix": model_prefix,
            "chip": args.chip,
            "onnx_path": str(onnx_path),
            "onnx_sha256": onnx_sha,
            "input_name": input_name,
            "input_width": width,
            "input_height": height,
            "mlir": str(mlir_path),
            "mlir_ops_report": str(ops_report_path) if mlir_op_count is not None else None,
            "calibration_table": str(cali_table_path) if cali_table_path else None,
            "calibration_table_sha256": (
                sha256_file(cali_table_path)
                if not args.dry_run and cali_table_path and cali_table_path.is_file()
                else None
            ),
            "calibration_dataset": cali_dataset_manifest,
        }
        if not args.dry_run:
            (work_dir / f"{model_prefix}_convert_report.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    # 3) model_deploy: MLIR -> cvimodel
    qtable_validation: dict[str, Any] | None = None
    deploy_args = ["--mlir", mlir, "--chip", args.chip]

    if args.variant in ("bf16", "bf16in"):
        deploy_args.extend(["--quantize", "BF16"])
    else:
        assert cali_arg is not None
        deploy_args.extend(["--quantize", "INT8", "--calibration_table", cali_arg])
        if qtable_path is not None:
            if not args.dry_run:
                qtable_validation = validate_qtable_against_mlir(
                    qtable_path,
                    [mlir_path, origin_mlir_path],
                    ops_report_path=ops_report_path,
                    require_all_matched=using_builtin_qtable or (not args.allow_unmatched_qtable),
                )
            qtable_arg = (
                f"{model_prefix}_qtable.txt"
                if args.dry_run
                else stage_local_file(qtable_path, work_dir, f"{model_prefix}_qtable.txt")
            )
            deploy_args.extend(["--quantize_table", qtable_arg])

    if quant_input:
        deploy_args.append("--quant_input")
    if args.strategy != 0:
        deploy_args.extend(["--shape_secs_search_strategy", str(args.strategy)])
    deploy_args.extend(args.extra_deploy_arg)

    output_rel_or_abs = build_output_model_name(
        model_prefix=model_prefix,
        chip=args.chip,
        variant=args.variant,
        quant_input=quant_input,
        has_qtable=qtable_path is not None,
        strategy=args.strategy,
        explicit_output=args.output_model,
    )
    out_path = (
        output_rel_or_abs.resolve()
        if output_rel_or_abs.is_absolute()
        else (work_dir / output_rel_or_abs).resolve()
    )
    if not args.dry_run:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    # model_deploy 会在工作目录按 --model 去掉后缀建中间目录，统一先产出到 work_dir 下的裸文件名
    deploy_model_name = out_path.name if out_path.name.endswith(".cvimodel") else f"{out_path.name}.cvimodel"
    deploy_model_path = work_dir / deploy_model_name
    deploy_args.extend(["--model", deploy_model_name])
    run_cmd([model_deploy, *deploy_args], work_dir, dry_run=args.dry_run)
    if not args.dry_run and deploy_model_path.resolve() != out_path:
        shutil.copyfile(deploy_model_path, out_path)

    model_info_path: str | None = None
    if not args.dry_run and out_path.is_file():
        model_info_path = collect_model_tool_info(tpu_mlir_bin, out_path, work_dir)

    summary = {
        "stage": "deploy",
        "dry_run": args.dry_run,
        "model": str(out_path),
        "bytes": out_path.stat().st_size if (not args.dry_run and out_path.is_file()) else None,
        "sha256": sha256_file(out_path) if (not args.dry_run and out_path.is_file()) else None,
        "chip": args.chip,
        "variant": args.variant,
        "quant_input": quant_input,
        "strategy": args.strategy,
        "model_prefix": model_prefix,
        "input_name": input_name,
        "input_width": width,
        "input_height": height,
        "expected_candidates": calc_expected_candidates(width, height),
        "onnx_path": str(onnx_path),
        "onnx_sha256": onnx_sha,
        "is_upstream_model": is_upstream_model,
        "rewrote_onnx": rewrote_onnx,
        "onnx_outputs": effective_onnx_meta["outputs"] if effective_onnx_meta else None,
        "output_contract_check": output_contract_check,
        "mlir_ops_report": str(ops_report_path) if mlir_op_count is not None else None,
        "mlir_op_count": mlir_op_count,
        "calibration_table": str(cali_table_path) if cali_table_path else None,
        "calibration_table_sha256": (
            sha256_file(cali_table_path)
            if (not args.dry_run and cali_table_path and cali_table_path.is_file())
            else None
        ),
        "qtable": str(qtable_path) if qtable_path is not None else None,
        "qtable_sha256": sha256_file(qtable_path) if qtable_path is not None else None,
        "qtable_validation": qtable_validation,
        "default_qtable_expected_sha256": EXPECTED_QTABLE_SHA256 if is_upstream_model else None,
        "model_tool_info": model_info_path,
    }
    if not args.dry_run:
        (work_dir / f"{model_prefix}_convert_report.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
