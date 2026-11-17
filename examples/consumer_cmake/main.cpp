#include "nano_armor_vision/armor_decode.hpp"
#include "nano_armor_vision/armor_detector.hpp"
#include "nano_armor_vision/ppm.hpp"
#ifdef NANO_ARMOR_VISION_HAS_PNP
#include "nano_armor_vision/armor_pnp.hpp"
#endif
#ifdef NANO_ARMOR_VISION_HAS_WORKER
#include "nano_armor_vision/vision_worker.hpp"
#endif
#ifdef NANO_ARMOR_VISION_HAS_JSON
#include "nano_armor_vision/config_json.hpp"
#endif

#include <array>
#include <cassert>
#include <iostream>
#include <vector>

int main() {
  using namespace nano_armor_vision;

  std::vector<uint8_t> pixels(640u * 480u * 3u, 124u);
  const ArmorImage image{pixels.data(), 640, 480};
  const ArmorLetterbox box = armorLetterbox(image, kArmorInputWidth, kArmorInputHeight);
  assert(box.valid && box.pad_x == 0 && box.pad_y == 0);

  std::vector<uint16_t> bf16;
  assert(writeArmorInputRgbBf16(image, box, &bf16));
  assert(bf16.size() == 3u * 640u * 480u);

  const std::vector<float> zero_tensor(
      static_cast<std::size_t>(kArmorFeatureCount) * kArmorCandidateCount, 0.0f);
  const ArmorDecodeResult decoded = decodeArmorV8(zero_tensor.data(), ArmorDecodeOptions{}, box);
  assert(decoded.ok && decoded.detections.empty());

#ifdef NANO_ARMOR_VISION_HAS_PNP
  ArmorCornerPnpConfig pnp_cfg;
  pnp_cfg.camera.fx_px = 520.0;
  pnp_cfg.camera.fy_px = 515.0;
  pnp_cfg.camera.cx_px = 319.5;
  pnp_cfg.camera.cy_px = 239.5;
  pnp_cfg.object_points_m = {
      Eigen::Vector3d(-0.0675, 0.0275, 0.0),
      Eigen::Vector3d(-0.0675, -0.0275, 0.0),
      Eigen::Vector3d(0.0675, -0.0275, 0.0),
      Eigen::Vector3d(0.0675, 0.0275, 0.0)};
  const std::array<Eigen::Vector2d, 4> px{
      Eigen::Vector2d(280.0, 260.0),
      Eigen::Vector2d(280.0, 220.0),
      Eigen::Vector2d(360.0, 220.0),
      Eigen::Vector2d(360.0, 260.0)};
  const auto pnp = solveArmorCorners(px, pnp_cfg);
  assert(pnp.valid && pnp.position_camera_m.z() > 0.0);
#endif

#ifdef NANO_ARMOR_VISION_HAS_WORKER
  VisionConfig bad_cfg;
  bool rejected = false;
  try {
    validateVisionConfig(bad_cfg);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
#endif

  std::cout << "consumer find_package check passed\n";
  return 0;
}
