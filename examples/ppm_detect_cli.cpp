/**
 * @file ppm_detect_cli.cpp
 * @brief 从 P6 PPM 读取图像并执行 NPU 装甲检测（及可选 PnP）的 JSON 输出命令行示例。
 */
#include "nano_armor_vision/armor_decode.hpp"
#include "nano_armor_vision/armor_detector.hpp"
#include "nano_armor_vision/ppm.hpp"
#ifdef NANO_ARMOR_VISION_HAS_PNP
#include "nano_armor_vision/armor_pnp.hpp"
#endif
#ifdef NANO_ARMOR_VISION_HAS_JSON
#include "nano_armor_vision/config_json.hpp"
#include <nlohmann/json.hpp>
#endif

#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

using namespace nano_armor_vision;

void printUsage(const char* argv0) {
  std::cerr << "用法: " << argv0 << " --image <file.ppm> [选项]\n"
            << "  --image <path>           输入 P6 PPM 图像路径（必需）\n"
            << "  --model <path>           cvimodel 路径（未传 --config 时必需）\n"
            << "  --library <path>         CVI 运行库路径（默认 libcviruntime.so）\n"
            << "  --my-color <0|1|2|red|blue|both>\n"
            << "                           己方颜色过滤：0/red=红、1/blue=蓝、2/both=保留双方\n"
            << "  --score-threshold <val>  置信度阈值 [0,1]（默认 0.5）\n"
            << "  --nms-threshold <val>    IoU NMS 阈值 [0,1]（默认 0.2）\n"
            << "  --config <path>          标定与模型 JSON 配置（需启用 JSON/PnP 构建）\n"
            << "  --pretty                 缩进格式化 JSON 输出\n"
            << "  --help                   显示此帮助\n";
}

ArmorSelfColor parseMyColorArg(const std::string& value) {
  if (value == "0" || value == "red") return ArmorSelfColor::kRed;
  if (value == "1" || value == "blue") return ArmorSelfColor::kBlue;
  if (value == "2" || value == "both") return ArmorSelfColor::kBoth;
  throw std::invalid_argument("invalid --my-color: " + value + " (expected 0|1|2|red|blue|both)");
}

float parseThresholdArg(const std::string& name, const std::string& raw) {
  std::size_t consumed = 0;
  float value = 0.0f;
  try {
    value = std::stof(raw, &consumed);
  } catch (const std::exception&) {
    throw std::invalid_argument("invalid " + name + ": " + raw);
  }
  if (consumed != raw.size() || !std::isfinite(value) || value < 0.0f || value > 1.0f) {
    throw std::invalid_argument(name + " must be finite and in [0, 1]: " + raw);
  }
  return value;
}

std::string jsonEscape(const std::string& text) {
  std::ostringstream out;
  out << '"';
  for (unsigned char ch : text) {
    switch (ch) {
      case '"': out << "\\\""; break;
      case '\\': out << "\\\\"; break;
      case '\b': out << "\\b"; break;
      case '\f': out << "\\f"; break;
      case '\n': out << "\\n"; break;
      case '\r': out << "\\r"; break;
      case '\t': out << "\\t"; break;
      default:
        if (ch < 0x20) {
          out << "\\u00" << std::hex << std::setw(2) << std::setfill('0')
              << static_cast<int>(ch) << std::dec;
        } else {
          out << static_cast<char>(ch);
        }
    }
  }
  out << '"';
  return out.str();
}

std::string jsonNumber(double value) {
  if (!std::isfinite(value)) return "null";
  std::ostringstream out;
  out << std::setprecision(9) << value;
  return out.str();
}

}  // namespace

int main(int argc, char** argv) {
  std::string image_path;
  std::optional<std::string> model_path;
  std::optional<std::string> library_path;
  std::optional<ArmorSelfColor> my_color;
  std::optional<float> score_threshold;
  std::optional<float> nms_threshold;
  std::string config_path;
  bool pretty = false;

  try {
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      auto needValue = [&](const std::string& flag) -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + flag);
        return argv[++i];
      };
      if (arg == "--help" || arg == "-h") {
        printUsage(argv[0]);
        return 0;
      } else if (arg == "--image") {
        image_path = needValue(arg);
      } else if (arg == "--model") {
        model_path = needValue(arg);
      } else if (arg == "--library") {
        library_path = needValue(arg);
      } else if (arg == "--my-color") {
        my_color = parseMyColorArg(needValue(arg));
      } else if (arg == "--score-threshold") {
        score_threshold = parseThresholdArg(arg, needValue(arg));
      } else if (arg == "--nms-threshold") {
        nms_threshold = parseThresholdArg(arg, needValue(arg));
      } else if (arg == "--config") {
        config_path = needValue(arg);
      } else if (arg == "--pretty") {
        pretty = true;
      } else {
        throw std::invalid_argument("unknown argument: " + arg);
      }
    }
    if (image_path.empty()) throw std::invalid_argument("--image is required");
  } catch (const std::exception& error) {
    std::cerr << "argument error: " << error.what() << '\n';
    return 2;
  }

  try {
    std::string resolved_model;
    std::string resolved_library = "libcviruntime.so";
    ArmorDecodeOptions decode_options;
    decode_options.my_color = kArmorSelfColorUnspecified;

    std::optional<int> expected_width;
    std::optional<int> expected_height;
#ifdef NANO_ARMOR_VISION_HAS_PNP
    std::optional<ArmorCalibrationConfig> calibration;
#endif

    if (!config_path.empty()) {
#ifndef NANO_ARMOR_VISION_HAS_JSON
      throw std::runtime_error("--config requires NANO_ARMOR_VISION_WITH_JSON=ON");
#else
      std::ifstream stream(config_path);
      if (!stream) throw std::runtime_error("cannot open config file: " + config_path);
      nlohmann::json doc;
      stream >> doc;
      if (!doc.is_object()) throw std::invalid_argument("config root must be a JSON object");
      if (doc.contains("model_path")) {
        if (!doc.at("model_path").is_string())
          throw std::invalid_argument("config model_path must be a string");
        resolved_model = doc.at("model_path").get<std::string>();
      }
      if (doc.contains("library_path")) {
        if (!doc.at("library_path").is_string())
          throw std::invalid_argument("config library_path must be a string");
        resolved_library = doc.at("library_path").get<std::string>();
      }
      auto strictInt32 = [](const nlohmann::json& val, const char* name) -> int {
        if (!val.is_number_integer())
          throw std::invalid_argument(std::string("config ") + name + " must be an integer");
        if (val.is_number_unsigned()) {
          const auto raw = val.get<uint64_t>();
          if (raw > static_cast<uint64_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument(std::string("config ") + name + " overflows int32");
          return static_cast<int>(raw);
        }
        const auto raw = val.get<int64_t>();
        if (raw < std::numeric_limits<int>::min() || raw > std::numeric_limits<int>::max())
          throw std::invalid_argument(std::string("config ") + name + " overflows int32");
        return static_cast<int>(raw);
      };
      if (doc.contains("my_color")) {
        decode_options.my_color =
            static_cast<ArmorSelfColor>(strictInt32(doc.at("my_color"), "my_color"));
      }
      if (doc.contains("score_threshold")) {
        if (!doc.at("score_threshold").is_number())
          throw std::invalid_argument("config score_threshold must be a number");
        decode_options.score_threshold =
            parseThresholdArg("config.score_threshold", doc.at("score_threshold").dump());
      }
      if (doc.contains("nms_threshold")) {
        if (!doc.at("nms_threshold").is_number())
          throw std::invalid_argument("config nms_threshold must be a number");
        decode_options.nms_threshold =
            parseThresholdArg("config.nms_threshold", doc.at("nms_threshold").dump());
      }
      bool want_pnp = true;
      if (doc.contains("enable_pnp")) {
        if (!doc.at("enable_pnp").is_boolean())
          throw std::invalid_argument("config enable_pnp must be a boolean");
        want_pnp = doc.at("enable_pnp").get<bool>();
      }
      if (want_pnp) {
#ifdef NANO_ARMOR_VISION_HAS_PNP
        calibration = parseCalibrationConfig(doc);
        expected_width = calibration->width;
        expected_height = calibration->height;
#else
        if (doc.contains("enable_pnp"))
          throw std::runtime_error("config enable_pnp=true requires NANO_ARMOR_VISION_WITH_PNP=ON");
#endif
      }
      if (!expected_width && doc.contains("width") && doc.contains("height")) {
        if (!doc.at("width").is_number_integer() || !doc.at("height").is_number_integer())
          throw std::invalid_argument("config width/height must be integers");
        expected_width = strictInt32(doc.at("width"), "width");
        expected_height = strictInt32(doc.at("height"), "height");
      }
#endif
    }

    if (model_path) resolved_model = *model_path;
    if (library_path) resolved_library = *library_path;
    if (my_color) decode_options.my_color = *my_color;
    if (score_threshold) decode_options.score_threshold = *score_threshold;
    if (nms_threshold) decode_options.nms_threshold = *nms_threshold;

    if (resolved_model.empty()) throw std::invalid_argument("--model (or config model_path) is required");
    const int color_int = static_cast<int>(decode_options.my_color);
    if (color_int != 0 && color_int != 1 && color_int != 2) {
      throw std::invalid_argument("--my-color (or config my_color) must be 0, 1, or 2");
    }

    const auto image = readPpm(image_path);
    if (!image) throw std::runtime_error("failed to read valid P6 PPM image: " + image_path);
    if (expected_width && expected_height &&
        (image->width != *expected_width || image->height != *expected_height)) {
      throw std::runtime_error("image dimensions mismatch configured calibration");
    }

    NpuArmorDetector detector(resolved_model, resolved_library);
    const ArmorImage view{image->rgb.data(), image->width, image->height};
    const NpuArmorFrameResult frame =
        detector.detect(view, image->rgb.size(), decode_options);
    if (!frame.decoded.ok) {
      throw std::runtime_error("decode failed: " + frame.decoded.error);
    }

    double pnp_ms = -1.0;
    bool pnp_enabled = false;
#ifdef NANO_ARMOR_VISION_HAS_PNP
    ArmorPose pose;
    if (calibration) {
      pnp_enabled = true;
      const auto pnp_begin = std::chrono::steady_clock::now();
      pose = selectArmorPose(frame.decoded.detections, *calibration);
      pnp_ms = std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - pnp_begin)
                   .count();
    }
#endif

    const std::string nl = pretty ? "\n" : "";
    const std::string i1 = pretty ? "  " : "";
    const std::string i2 = pretty ? "    " : "";
    const std::string i3 = pretty ? "      " : "";
    const std::string sp = pretty ? " " : "";

    std::ostringstream out;
    out << "{" << nl;
    out << i1 << "\"schema\":" << sp << "\"nano-armor-vision-detect/v1\"," << nl;
    out << i1 << "\"image\":" << sp << "{" << nl;
    out << i2 << "\"path\":" << sp << jsonEscape(image_path) << "," << nl;
    out << i2 << "\"width\":" << sp << image->width << "," << nl;
    out << i2 << "\"height\":" << sp << image->height << "," << nl;
    out << i2 << "\"frame_seq\":" << sp << image->frame_seq << "," << nl;
    out << i2 << "\"timestamp_us\":" << sp << image->timestamp_us << nl;
    out << i1 << "}," << nl;
    out << i1 << "\"model_path\":" << sp << jsonEscape(resolved_model) << "," << nl;
    out << i1 << "\"library_path\":" << sp << jsonEscape(resolved_library) << "," << nl;
    out << i1 << "\"my_color\":" << sp << color_int << "," << nl;
    out << i1 << "\"score_threshold\":" << sp << jsonNumber(decode_options.score_threshold) << "," << nl;
    out << i1 << "\"nms_threshold\":" << sp << jsonNumber(decode_options.nms_threshold) << "," << nl;
    out << i1 << "\"stage_ms\":" << sp << "{" << nl;
    out << i2 << "\"preprocess\":" << sp << jsonNumber(frame.stage_ms[0]) << "," << nl;
    out << i2 << "\"forward\":" << sp << jsonNumber(frame.stage_ms[1]) << "," << nl;
    out << i2 << "\"output_copy\":" << sp << jsonNumber(frame.stage_ms[2]) << "," << nl;
    out << i2 << "\"decode\":" << sp << jsonNumber(frame.stage_ms[3]) << "," << nl;
    out << i2 << "\"pnp\":" << sp << (pnp_enabled ? jsonNumber(pnp_ms) : "null") << nl;
    out << i1 << "}," << nl;
    out << i1 << "\"detection_count\":" << sp << frame.decoded.detections.size() << "," << nl;
    out << i1 << "\"detections\":" << sp << "[";
    if (!frame.decoded.detections.empty()) out << nl;
    for (std::size_t idx = 0; idx < frame.decoded.detections.size(); ++idx) {
      const auto& d = frame.decoded.detections[idx];
      const char* cls_name = (d.class_id >= 0 && d.class_id < kArmorClassCount)
                                 ? kArmorClassNames[static_cast<std::size_t>(d.class_id)]
                                 : "unknown";
      const char* clr_name = (d.color_id >= 0 && d.color_id < kArmorColorCount)
                                 ? kArmorColorNames[static_cast<std::size_t>(d.color_id)]
                                 : "unknown";
      out << i2 << "{" << nl;
      out << i3 << "\"class_id\":" << sp << d.class_id << "," << nl;
      out << i3 << "\"class_name\":" << sp << jsonEscape(cls_name) << "," << nl;
      out << i3 << "\"color_id\":" << sp << d.color_id << "," << nl;
      out << i3 << "\"color_name\":" << sp << jsonEscape(clr_name) << "," << nl;
      out << i3 << "\"size\":" << sp << d.size << "," << nl;
      out << i3 << "\"score\":" << sp << jsonNumber(d.score) << "," << nl;
      out << i3 << "\"bbox\":" << sp << "{\"left\":" << sp << d.left << ",\"top\":" << sp << d.top
          << ",\"width\":" << sp << d.width << ",\"height\":" << sp << d.height << "}," << nl;
      out << i3 << "\"keypoints_px\":" << sp << "[";
      for (std::size_t p = 0; p < d.points.size(); ++p) {
        if (p > 0) out << "," << sp;
        out << "[" << jsonNumber(d.points[p].x) << "," << sp << jsonNumber(d.points[p].y) << "]";
      }
      out << "]" << nl;
      out << i2 << "}" << (idx + 1 < frame.decoded.detections.size() ? "," : "") << nl;
    }
    out << (frame.decoded.detections.empty() ? "" : i1) << "]," << nl;
    out << i1 << "\"pose\":" << sp << "{" << nl;
    out << i2 << "\"enabled\":" << sp << (pnp_enabled ? "true" : "false") << "," << nl;
#ifdef NANO_ARMOR_VISION_HAS_PNP
    out << i2 << "\"pnp_valid\":" << sp << (pose.pnp_valid ? "true" : "false") << "," << nl;
    out << i2 << "\"selected_class_id\":" << sp << pose.selected_class_id << "," << nl;
    out << i2 << "\"selected_color_id\":" << sp << pose.selected_color_id << "," << nl;
    out << i2 << "\"selected_size\":" << sp << pose.selected_size << "," << nl;
    out << i2 << "\"selected_score\":" << sp << jsonNumber(pose.selected_score) << "," << nl;
    out << i2 << "\"reprojection_error_px\":" << sp
        << (pose.pnp_valid ? jsonNumber(pose.pnp.reprojection_error_px) : "null") << "," << nl;
    out << i2 << "\"position_camera_m\":" << sp << "["
        << jsonNumber(pose.pnp.position_camera_m.x()) << "," << sp
        << jsonNumber(pose.pnp.position_camera_m.y()) << "," << sp
        << jsonNumber(pose.pnp.position_camera_m.z()) << "]," << nl;
    out << i2 << "\"position_body_m\":" << sp << "["
        << jsonNumber(pose.position_body_m.x()) << "," << sp
        << jsonNumber(pose.position_body_m.y()) << "," << sp
        << jsonNumber(pose.position_body_m.z()) << "]," << nl;
    out << i2 << "\"corners_project_order_px\":" << sp << "[";
    for (std::size_t c = 0; c < pose.pnp.corners.size(); ++c) {
      if (c > 0) out << "," << sp;
      out << "[" << jsonNumber(pose.pnp.corners[c].x()) << "," << sp
          << jsonNumber(pose.pnp.corners[c].y()) << "]";
    }
    out << "]" << nl;
#else
    out << i2 << "\"pnp_valid\":" << sp << "false" << nl;
#endif
    out << i1 << "}" << nl;
    out << "}" << '\n';
    std::cout << out.str();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
