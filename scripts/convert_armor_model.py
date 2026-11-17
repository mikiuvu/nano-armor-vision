#!/usr/bin/env python3
"""@file convert_armor_model.py
@brief 获取固定 commit 上游 ONNX 并用 TPU-MLIR 转换 cv181x cvimodel 的配方脚本。
@note bf16 / bf16in 仅需上游 ONNX 与 TPU-MLIR 即可转换；Candidate C（混合 INT8）需要仓库内
      量化表 scripts/configs/candidate_c_qtable.txt、--strategy 1、用户提供的 cv181x
      校准表（--calibration-table）以及 tpu-mlir v1.30.2-20260831。
"""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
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
    request = urllib.request.Request(ONNX_URL, headers={"User-Agent": "nano-armor-vision/0.1"})
    with urllib.request.urlopen(request, timeout=600) as response:
        dest.write_bytes(response.read())
    actual = sha256_file(dest)
    if actual != ONNX_SHA256:
        raise RuntimeError(f"{dest.name} SHA-256 mismatch: {actual} != {ONNX_SHA256}")
    return dest


def run_cmd(argv: list[str], cwd: Path) -> None:
    print("+", shlex.join(argv), flush=True)
    subprocess.run(argv, cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        choices=("bf16", "bf16in", "candidate_c"),
        default="bf16in",
        help="bf16=FP32输入BF16；bf16in=native BF16输入（--quant_input）；candidate_c=混合INT8（需自供校准表）",
    )
    parser.add_argument("--work-dir", type=Path, default=Path("work/model-convert"))
    parser.add_argument("--onnx-path", type=Path, default=None, help="本地 ONNX 路径（省略时从上游拉取）")
    parser.add_argument("--tpu-mlir-bin", type=Path, required=True, help="含 model_transform/model_deploy 的 bin 目录")
    parser.add_argument("--strategy", type=int, choices=(0, 1, 2), default=0, help="层调度搜索策略")
    parser.add_argument("--calibration-table", type=Path, default=None, help="candidate_c 必需：INT8 校准表")
    parser.add_argument("--qtable", type=Path, default=DEFAULT_QTABLE, help="candidate_c 量化表")
    args = parser.parse_args()

    if args.variant == "candidate_c" and args.calibration_table is None:
        parser.error(
            "candidate_c requires --calibration-table (not bundled; generate with run_calibration "
            "or supply a verified cv181x calibration table)"
        )

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    onnx = args.onnx_path.resolve() if args.onnx_path else fetch_onnx(work_dir / ONNX_NAME)
    if sha256_file(onnx) != ONNX_SHA256:
        raise SystemExit(f"ONNX SHA-256 mismatch: {onnx}")

    tpu_mlir_bin = args.tpu_mlir_bin.resolve()
    model_transform = str(tpu_mlir_bin / "model_transform")
    model_deploy = str(tpu_mlir_bin / "model_deploy")
    mlir = "infantry_v8n.mlir"
    run_cmd(
        [
            model_transform,
            "--model_name", "infantry_v8n",
            "--model_def", str(onnx),
            "--input_shapes", "[[1,3,480,640]]",
            "--input_types", "float32",
            "--mlir", mlir,
        ],
        work_dir,
    )

    qtable_path = None
    if args.variant == "bf16":
        model_name = "infantry_v8n_cv181x_BF16.cvimodel"
        deploy_args = ["--mlir", mlir, "--chip", "cv181x", "--quantize", "BF16"]
    elif args.variant == "bf16in":
        model_name = "infantry_v8n_cv181x_BF16_quantinput.cvimodel"
        deploy_args = ["--mlir", mlir, "--chip", "cv181x", "--quantize", "BF16", "--quant_input"]
    else:
        cali_path = args.calibration_table.resolve()
        if not cali_path.is_file():
            raise SystemExit(f"missing calibration table: {cali_path}")
        qtable_path = args.qtable.resolve()
        if not qtable_path.is_file():
            raise SystemExit(f"missing qtable: {qtable_path}")
        model_name = "infantry_v8n_cv181x_INT8_bf16input_C_p3stem_silu.cvimodel"
        deploy_args = [
            "--mlir", mlir,
            "--chip", "cv181x",
            "--quantize", "INT8",
            "--calibration_table", str(cali_path),
            "--quantize_table", str(qtable_path),
            "--quant_input",
        ]

    if args.strategy != 0:
        model_name = model_name.removesuffix(".cvimodel") + f"_strategy{args.strategy}.cvimodel"
        deploy_args.extend(["--shape_secs_search_strategy", str(args.strategy)])
    deploy_args.extend(["--model", model_name])
    run_cmd([model_deploy, *deploy_args], work_dir)

    out_path = work_dir / model_name
    print(json.dumps({
        "model": str(out_path),
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "onnx_sha256": ONNX_SHA256,
        "qtable_sha256": sha256_file(qtable_path) if qtable_path is not None else None,
        "default_qtable_expected_sha256": EXPECTED_QTABLE_SHA256,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
