#!/usr/bin/env python3
"""@file fetch_cvi_headers.py
@brief 从固定 commit 的 sophgo/tpu-mlir 获取 CVITEK 运行时头文件并校验 SHA-256。
@note 头文件携带 Cvitek 版权声明（无附带开源许可文本），不随本仓库分发，请按上游条款使用。
"""

import argparse
import hashlib
from pathlib import Path
import urllib.request

TPUMLIR_COMMIT = "ecc9dd6c32e79517807610c51a9bbfdd66c41029"
BASE_URL = (
    f"https://raw.githubusercontent.com/sophgo/tpu-mlir/"
    f"{TPUMLIR_COMMIT}/third_party/CV18xx/include"
)
HEADERS = {
    "cviruntime.h": "2de3d90c64b0e450ddbd7a9b78f0c322dee53d55734e9881c2ffe78eabe9aef1",
    "cvitpu_debug.h": "7a32bb7298a0ff7998b9e6d08c62ef9539a18838dbf1400fbc8264a63a7be212",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ensure_headers(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in HEADERS.items():
        path = output_dir / name
        if path.is_file():
            digest = sha256_bytes(path.read_bytes())
            if digest == expected:
                print(f"verified existing {path} ({digest})")
                continue
        url = f"{BASE_URL}/{name}"
        request = urllib.request.Request(url, headers={"User-Agent": "nano-armor-vision/0.1"})
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
        digest = sha256_bytes(data)
        if digest != expected:
            raise RuntimeError(f"{name} SHA-256 mismatch: got {digest}, expected {expected}")
        path.write_bytes(data)
        print(f"fetched {path} ({digest})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("work/cvi-sdk/include"),
        help="头文件输出目录（传给 CMake -DCVI_SDK_INCLUDE_DIR=...）",
    )
    args = parser.parse_args()
    ensure_headers(args.output_dir)


if __name__ == "__main__":
    main()
