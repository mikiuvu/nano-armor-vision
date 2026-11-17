#!/usr/bin/env python3
"""End-to-end CLI tests for nano_armor_detect (PPM -> JSON + optional PnP + error exits)."""

import argparse
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile


def write_ppm(path: Path, width: int, height: int, pattern: bool = True) -> None:
    pixels = bytearray(width * height * 3)
    if pattern:
        for y in range(height):
            for x in range(width):
                base = (y * width + x) * 3
                pixels[base] = (x + 3 * y) % 256
                pixels[base + 1] = (x + 3 * y + 71) % 256
                pixels[base + 2] = (x + 3 * y + 142) % 256
    header = f"P6\n# frame_seq=7 timestamp_us=123456\n{width} {height}\n255\n".encode("ascii")
    path.write_bytes(header + pixels)


def write_pattern_ppm(path: Path) -> None:
    # Matches mock_cviruntime CheckDetectorInput frame 0 pattern: (x + 3*y + 71*c) % 256.
    width, height = 640, 480
    pixels = bytearray(width * height * 3)
    for y in range(height):
        for x in range(width):
            base = (y * width + x) * 3
            for c in range(3):
                pixels[base + c] = (x + 3 * y + 71 * c) % 256
    header = f"P6\n# frame_seq=1 timestamp_us=1000\n{width} {height}\n255\n".encode("ascii")
    path.write_bytes(header + pixels)


def write_valid_tensor_for_pnp(path: Path) -> None:
    # Small armor plate centered at (0, 0, 1.0) m in camera frame using calibration.example.json intrinsics:
    # fx=520, fy=515, cx=319.5, cy=239.5; small plate LB(-0.0675, 0.0275, 0), LT(-0.0675, -0.0275, 0),
    # RT(0.0675, -0.0275, 0), RB(0.0675, 0.0275, 0).
    # Projected pixels:
    # LB = (319.5 - 520*0.0675, 239.5 + 515*0.0275) = (284.4, 253.6625)
    # LT = (284.4, 225.3375)
    # RT = (354.6, 225.3375)
    # RB = (354.6, 253.6625)
    # Model output point order is LT(0), LB(1), RB(2), RT(3).
    stride = 6300
    features = 21
    data = [0.0] * (features * stride)
    data[0 * stride + 0] = 1.0  # blue
    data[(4 + 3) * stride + 0] = 0.88  # class 3 (3号步兵, size=0)
    pts_lt_lb_rb_rt = [
        (284.4, 225.3375),
        (284.4, 253.6625),
        (354.6, 253.6625),
        (354.6, 225.3375),
    ]
    for p_idx, (px, py) in enumerate(pts_lt_lb_rb_rt):
        data[(13 + p_idx * 2) * stride + 0] = px
        data[(13 + p_idx * 2 + 1) * stride + 0] = py
    path.write_bytes(struct.pack(f"<{len(data)}f", *data))


def run_cli(cli: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(cli), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--mock-lib", type=Path, required=True)
    parser.add_argument("--example-config", type=Path, required=True)
    parser.add_argument("--with-pnp", type=int, required=True)
    parser.add_argument("--with-json", type=int, required=True)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="nav_cli_e2e_") as tmp:
        tmp_dir = Path(tmp)
        ppm_pattern = tmp_dir / "pattern.ppm"
        ppm_black = tmp_dir / "black.ppm"
        ppm_small = tmp_dir / "small.ppm"
        write_pattern_ppm(ppm_pattern)
        write_ppm(ppm_black, 640, 480, pattern=False)
        write_ppm(ppm_small, 320, 240, pattern=False)

        # 1. Core CLI detection (no config file): detector-u8 returns 2 targets (class 1 blue, class 3 red).
        res = run_cli(args.cli, [
            "--image", str(ppm_pattern),
            "--model", "detector-u8",
            "--library", str(args.mock_lib),
            "--my-color", "both",
            "--pretty",
        ])
        assert res.returncode == 0, f"core cli failed: {res.stderr}"
        payload = json.loads(res.stdout)
        assert payload["schema"] == "nano-armor-vision-detect/v1"
        assert payload["image"]["width"] == 640 and payload["image"]["height"] == 480
        assert payload["image"]["frame_seq"] == 1 and payload["image"]["timestamp_us"] == 1000
        assert payload["detection_count"] == 2
        assert len(payload["detections"]) == 2
        assert payload["detections"][0]["class_id"] == 1
        assert payload["detections"][0]["color_id"] == 0
        assert payload["detections"][1]["class_id"] == 3
        assert payload["detections"][1]["color_id"] == 1
        assert payload["pose"]["enabled"] is False
        assert payload["pose"]["pnp_valid"] is False
        assert payload["stage_ms"]["pnp"] is None
        for k in ("preprocess", "forward", "output_copy", "decode"):
            assert payload["stage_ms"][k] >= 0.0

        # 2. Zero-detection valid JSON (empty tensor-file).
        zero_tensor = tmp_dir / "zero.f32"
        zero_tensor.write_bytes(b"\x00" * (21 * 6300 * 4))
        res_empty = run_cli(args.cli, [
            "--image", str(ppm_black),
            "--model", f"tensor-file:{zero_tensor.resolve()}",
            "--library", str(args.mock_lib),
            "--my-color", "red",
        ])
        assert res_empty.returncode == 0, f"zero-det cli failed: {res_empty.stderr}"
        payload_empty = json.loads(res_empty.stdout)
        assert payload_empty["detection_count"] == 0
        assert payload_empty["detections"] == []

        # 3. Full PnP CLI E2E with calibration.example.json + tensor-file producing real 3D PnP!
        if args.with_pnp and args.with_json:
            pnp_tensor = tmp_dir / "pnp_plate.f32"
            write_valid_tensor_for_pnp(pnp_tensor)
            # Own color = blue (1) filters out blue target (calibration.example.json defaults to my_color=1).
            res_filtered = run_cli(args.cli, [
                "--image", str(ppm_black),
                "--config", str(args.example_config),
                "--model", f"tensor-file:{pnp_tensor.resolve()}",
                "--library", str(args.mock_lib),
            ])
            assert res_filtered.returncode == 0, f"filtered pnp cli failed: {res_filtered.stderr}"
            filtered_payload = json.loads(res_filtered.stdout)
            assert filtered_payload["detection_count"] == 0
            assert filtered_payload["pose"]["enabled"] is True
            assert filtered_payload["pose"]["pnp_valid"] is False

            # Own color = red (0) keeps blue enemy armor and solves 3D PnP.
            res_pnp = run_cli(args.cli, [
                "--image", str(ppm_black),
                "--config", str(args.example_config),
                "--model", f"tensor-file:{pnp_tensor.resolve()}",
                "--library", str(args.mock_lib),
                "--my-color", "0",
            ])
            assert res_pnp.returncode == 0, f"pnp cli failed: {res_pnp.stderr}"
            pnp_payload = json.loads(res_pnp.stdout)
            assert pnp_payload["detection_count"] == 1
            assert pnp_payload["stage_ms"]["pnp"] >= 0.0
            pose = pnp_payload["pose"]
            assert pose["enabled"] is True
            assert pose["pnp_valid"] is True
            assert pose["selected_class_id"] == 3
            assert pose["selected_color_id"] == 0
            assert pose["selected_size"] == 0
            assert abs(pose["selected_score"] - 0.88) < 1e-5
            assert pose["reprojection_error_px"] < 1e-2
            cam = pose["position_camera_m"]
            body = pose["position_body_m"]
            # Camera Z = 1.0 m -> canonical camera_to_body_rotation maps (0,0,1) to body (1,0,0)!
            assert math.isclose(cam[0], 0.0, abs_tol=1e-4)
            assert math.isclose(cam[1], 0.0, abs_tol=1e-4)
            assert math.isclose(cam[2], 1.0, abs_tol=1e-4)
            assert math.isclose(body[0], 1.0, abs_tol=1e-4)
            assert math.isclose(body[1], 0.0, abs_tol=1e-4)
            assert math.isclose(body[2], 0.0, abs_tol=1e-4)

            # Geometry mismatch against calibration JSON -> non-zero exit
            bad_geom = run_cli(args.cli, [
                "--image", str(ppm_small),
                "--config", str(args.example_config),
                "--model", f"tensor-file:{pnp_tensor.resolve()}",
                "--library", str(args.mock_lib),
            ])
            assert bad_geom.returncode != 0

            # Bad JSON config (missing my_color) -> non-zero exit
            bad_cfg_path = tmp_dir / "bad_cfg.json"
            cfg_data = json.loads(args.example_config.read_text(encoding="utf-8"))
            del cfg_data["my_color"]
            bad_cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")
            bad_cfg = run_cli(args.cli, [
                "--image", str(ppm_black),
                "--config", str(bad_cfg_path),
            ])
            assert bad_cfg.returncode != 0

        # 4. Abnormal CLI exits (bad args, missing file, bad library, forward failure).
        bad_cases = [
            [],
            ["--unknown-flag"],
            ["--image", str(ppm_black), "--model", "detector-u8", "--my-color", "green"],
            ["--image", str(ppm_black), "--model", "detector-u8", "--my-color", "0", "--score-threshold", "1.5"],
            ["--image", str(tmp_dir / "absent.ppm"), "--model", "detector-u8", "--library", str(args.mock_lib), "--my-color", "0"],
            ["--image", str(ppm_black), "--model", "detector-u8", "--library", "/nonexistent/libcviruntime.so", "--my-color", "0"],
            ["--image", str(ppm_pattern), "--model", "detector-forward-fail", "--library", str(args.mock_lib), "--my-color", "0"],
        ]
        for argv in bad_cases:
            bad = run_cli(args.cli, argv)
            assert bad.returncode != 0, f"expected non-zero exit for {argv}, got 0: {bad.stdout}"

    print("cli e2e: OK")


if __name__ == "__main__":
    main()
