/**
 * @file test_ppm.cpp
 * @brief P6 PPM 严格读取器回归测试：覆盖 LF/CRLF、首像素空白字节、截断、非整数/越界尺寸及元数据。
 */
#include "nano_armor_vision/ppm.hpp"

#include <cassert>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace nano_armor_vision;

namespace {

std::filesystem::path WriteBytes(const std::string& name, const std::string& header,
                                 const std::vector<uint8_t>& payload) {
  const auto dir = std::filesystem::current_path() / "ppm_test_files";
  std::filesystem::create_directories(dir);
  const auto path = dir / name;
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  assert(out.good());
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  if (!payload.empty()) {
    out.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size()));
  }
  out.close();
  assert(out.good());
  return path;
}

void CheckValidWithLfAndWhitespaceFirstPixels() {
  // 2x2 RGB: 12 字节，首像素含 0x0A ('\n')、0x20 (' ')、0x0D ('\r')
  const std::vector<uint8_t> pixels{0x0Au, 0x20u, 0x0Du, 0x09u, 0x23u, 0xFFu,
                                    0x00u, 0x7Fu, 0x80u, 0x11u, 0x22u, 0x33u};
  const auto path = WriteBytes(
      "lf_ws.ppm", "P6\n# frame_seq=42 timestamp_us=987654321\n2 2\n255\n", pixels);
  const auto img = readPpm(path.string());
  assert(img.has_value());
  assert(img->width == 2 && img->height == 2);
  assert(img->frame_seq == 42 && img->timestamp_us == 987654321u);
  assert(img->rgb == pixels);
}

void CheckValidWithCrlfAndWhitespaceFirstPixels() {
  // 255 后的 CRLF (\r\n) 必须作为单一分隔符跳过，不能把 \n 当首像素，也不能吞并随后的 0x20/0x0A
  const std::vector<uint8_t> pixels{0x20u, 0x0Au, 0x0Du, 0x09u, 0x00u, 0x01u,
                                    0x02u, 0x03u, 0x04u, 0x05u, 0x06u, 0x07u};
  const auto path = WriteBytes(
      "crlf_ws.ppm", "P6\r\n# timestamp_us=555 frame_seq=7\r\n2 2\r\n255\r\n", pixels);
  const auto img = readPpm(path.string());
  assert(img.has_value());
  assert(img->width == 2 && img->height == 2);
  assert(img->frame_seq == 7 && img->timestamp_us == 555u);
  assert(img->rgb == pixels);

  // 单个空格分隔 255 与首像素 0x0A
  const auto space_path = WriteBytes("space_nl.ppm", "P6 2 2 255 ", pixels);
  const auto space_img = readPpm(space_path.string());
  assert(space_img.has_value());
  assert(space_img->rgb == pixels);

  // 单个 CR 分隔 255 与首像素 0x20
  const auto cr_path = WriteBytes("cr_space.ppm", "P6\r2 2\r255\r", pixels);
  const auto cr_img = readPpm(cr_path.string());
  assert(cr_img.has_value());
  assert(cr_img->rgb == pixels);
}

void CheckInvalidCasesRejected() {
  const std::vector<uint8_t> twelve(12, 0x55u);
  const std::vector<uint8_t> eleven(11, 0x55u);
  const std::vector<uint8_t> thirteen(13, 0x55u);

  // 截断、多字节、缺少首像素等
  assert(!readPpm(WriteBytes("truncated.ppm", "P6\n2 2\n255\n", eleven).string()).has_value());
  assert(!readPpm(WriteBytes("extra.ppm", "P6\n2 2\n255\n", thirteen).string()).has_value());

  // 非整数或带尾随字符的尺寸与 maxval
  assert(!readPpm(WriteBytes("junk_w.ppm", "P6\n2junk 2\n255\n", twelve).string()).has_value());
  assert(!readPpm(WriteBytes("junk_h.ppm", "P6\n2 2abc\n255\n", twelve).string()).has_value());
  assert(!readPpm(WriteBytes("plus_w.ppm", "P6\n+2 2\n255\n", twelve).string()).has_value());
  assert(!readPpm(WriteBytes("neg_w.ppm", "P6\n-2 2\n255\n", twelve).string()).has_value());
  assert(!readPpm(WriteBytes("zero_w.ppm", "P6\n0 2\n255\n", twelve).string()).has_value());
  assert(!readPpm(WriteBytes("huge_w.ppm", "P6\n4097 2\n255\n", twelve).string()).has_value());
  assert(!readPpm(WriteBytes("bad_max.ppm", "P6\n2 2\n254\n", twelve).string()).has_value());
  assert(!readPpm(WriteBytes("junk_max.ppm", "P6\n2 2\n255junk\n", twelve).string()).has_value());
  assert(!readPpm(WriteBytes("bad_magic.ppm", "P3\n2 2\n255\n", twelve).string()).has_value());
  assert(!readPpm(WriteBytes("nospace_magic.ppm", "P62 2\n255\n", twelve).string()).has_value());

  // 非法注释 metadata
  assert(!readPpm(WriteBytes("bad_ts.ppm", "P6\n# timestamp_us=12abc\n2 2\n255\n", twelve).string())
              .has_value());
  assert(!readPpm(WriteBytes("bad_seq.ppm", "P6\n# frame_seq=-1\n2 2\n255\n", twelve).string())
              .has_value());
}

}  // namespace

int main() {
  CheckValidWithLfAndWhitespaceFirstPixels();
  CheckValidWithCrlfAndWhitespaceFirstPixels();
  CheckInvalidCasesRejected();
  std::filesystem::remove_all(std::filesystem::current_path() / "ppm_test_files");
  std::cout << "ppm: OK\n";
  return 0;
}
