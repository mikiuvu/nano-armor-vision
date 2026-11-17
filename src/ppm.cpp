/**
 * @file ppm.cpp
 * @brief ppm.hpp 的实现：严格按 P6 语法读取 RGB PPM 图像与可选帧元数据注释。
 */
#include "nano_armor_vision/ppm.hpp"

#include <charconv>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>

namespace nano_armor_vision {
namespace {

bool isAsciiWhitespace(char ch) {
  return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\v' || ch == '\f';
}

bool isAsciiDigit(char ch) { return ch >= '0' && ch <= '9'; }

bool parseStrictUint64(const std::string& text, uint64_t* out) {
  if (text.empty()) return false;
  for (char ch : text) {
    if (!isAsciiDigit(ch)) return false;
  }
  uint64_t value = 0;
  const char* begin = text.data();
  const char* end = begin + text.size();
  const auto res = std::from_chars(begin, end, value, 10);
  if (res.ec != std::errc{} || res.ptr != end) return false;
  *out = value;
  return true;
}

bool parseMetadataKey(const std::string& comment, const std::string& key, uint64_t* out) {
  std::size_t pos = 0;
  bool found = false;
  while (pos < comment.size()) {
    const std::size_t hit = comment.find(key, pos);
    if (hit == std::string::npos) break;
    if (hit > 0 && !isAsciiWhitespace(comment[hit - 1])) {
      pos = hit + 1;
      continue;
    }
    const std::size_t val_start = hit + key.size();
    std::size_t val_end = val_start;
    while (val_end < comment.size() && !isAsciiWhitespace(comment[val_end])) ++val_end;
    uint64_t parsed = 0;
    if (!parseStrictUint64(comment.substr(val_start, val_end - val_start), &parsed)) {
      return false;
    }
    *out = parsed;
    found = true;
    pos = val_end;
  }
  (void)found;
  return true;
}

bool skipWhitespaceAndComments(std::istream& stream, PpmImage* image) {
  for (;;) {
    const int next = stream.peek();
    if (next == std::char_traits<char>::eof()) return true;
    const char ch = static_cast<char>(next);
    if (isAsciiWhitespace(ch)) {
      stream.get();
      continue;
    }
    if (ch == '#') {
      stream.get();
      std::string comment;
      char c = 0;
      while (stream.get(c)) {
        if (c == '\n' || c == '\r') break;
        comment.push_back(c);
      }
      if (!parseMetadataKey(comment, "frame_seq=", &image->frame_seq)) return false;
      if (!parseMetadataKey(comment, "timestamp_us=", &image->timestamp_us)) return false;
      continue;
    }
    return true;
  }
}

bool readStrictPositiveInt(std::istream& stream, PpmImage* image, int min_val, int max_val,
                           bool allow_comment_after, int* out) {
  if (!skipWhitespaceAndComments(stream, image)) return false;
  std::string token;
  for (;;) {
    const int next = stream.peek();
    if (next == std::char_traits<char>::eof()) break;
    const char ch = static_cast<char>(next);
    if (isAsciiWhitespace(ch) || (allow_comment_after && ch == '#')) break;
    token.push_back(static_cast<char>(stream.get()));
    if (token.size() > 10) return false;
  }
  uint64_t parsed = 0;
  if (!parseStrictUint64(token, &parsed)) return false;
  if (parsed < static_cast<uint64_t>(min_val) || parsed > static_cast<uint64_t>(max_val)) {
    return false;
  }
  *out = static_cast<int>(parsed);
  return true;
}

}  // namespace

std::optional<PpmImage> readPpm(const std::string& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) return std::nullopt;

  char magic[2]{};
  if (!stream.read(magic, 2) || magic[0] != 'P' || magic[1] != '6') return std::nullopt;
  const int after_magic = stream.peek();
  if (after_magic == std::char_traits<char>::eof() ||
      !isAsciiWhitespace(static_cast<char>(after_magic))) {
    return std::nullopt;
  }

  PpmImage image;
  int max_channel = 0;
  if (!readStrictPositiveInt(stream, &image, 1, 4096, true, &image.width)) return std::nullopt;
  if (!readStrictPositiveInt(stream, &image, 1, 4096, true, &image.height)) return std::nullopt;
  if (!readStrictPositiveInt(stream, &image, 255, 255, false, &max_channel)) return std::nullopt;

  // 255 后只允许一个空白分隔符（或一组 CRLF），不能跳过紧随其后的首像素字节（如 0x0A/0x20）。
  char sep = 0;
  if (!stream.get(sep) || !isAsciiWhitespace(sep)) return std::nullopt;
  if (sep == '\r' && stream.peek() == '\n') {
    stream.get();
  }

  const std::size_t expected =
      static_cast<std::size_t>(image.width) * static_cast<std::size_t>(image.height) * 3u;
  image.rgb.resize(expected);
  stream.read(reinterpret_cast<char*>(image.rgb.data()),
              static_cast<std::streamsize>(expected));
  if (stream.gcount() != static_cast<std::streamsize>(expected)) return std::nullopt;
  if (stream.peek() != std::char_traits<char>::eof()) return std::nullopt;
  return image;
}

}  // namespace nano_armor_vision
