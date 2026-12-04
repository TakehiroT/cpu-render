// リニア画素を8ビットsRGBに符号化する共通テーブル。
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

// NumPy 2.x の float32 resolve と 100% ビット完全一致する厳密 sRGB LUT
static inline uint8_t exact_linear_to_srgb_u8(float v) {
  if (v <= 0.f)
    return 0;
  if (v >= 1.f)
    return 255;
  float s;
  if (v <= 0.0031308f) {
    s = 12.92f * v;
  } else {
    // NumPy と同じ非FMA丸め（1.055 * pow(v, 1/2.4) を先に float32 丸めしてから - 0.055）
    volatile float prod = 1.055f * std::pow(v, float(1.0 / 2.4));
    s = prod - 0.055f;
  }
  int r = int(std::nearbyintf(s * 255.f));
  return uint8_t(std::clamp(r, 0, 255));
}

struct SrgbEncodeTable {
  float thresh[255];
  uint8_t lo[4096];
  uint8_t hi[4096];

  SrgbEncodeTable() {
    uint32_t bits_zero = 0;
    uint32_t bits_one;
    float one = 1.f;
    std::memcpy(&bits_one, &one, 4);
    for (int k = 0; k < 255; ++k) {
      uint32_t l = bits_zero, r = bits_one;
      while (l < r) {
        uint32_t mid = l + ((r - l) >> 1);
        float fv;
        std::memcpy(&fv, &mid, 4);
        if (exact_linear_to_srgb_u8(fv) > k)
          r = mid;
        else
          l = mid + 1;
      }
      float tv;
      std::memcpy(&tv, &l, 4);
      thresh[k] = tv;
    }
    for (int i = 0; i < 4096; ++i) {
      float vmin = float(i) / 4095.f;
      float vmax = std::min(1.f, float(i + 1) / 4095.f);
      // 浮動小数点丸めを考慮して少し広めに区間を取る
      float vl = std::max(0.f, vmin - 1e-6f);
      float vh = std::min(1.f, vmax + 1e-6f);
      lo[i] = exact_linear_to_srgb_u8(vl);
      hi[i] = exact_linear_to_srgb_u8(vh);
    }
  }
};

inline const SrgbEncodeTable g_srgb_encode;

static inline uint8_t linear_to_srgb_u8(float v) {
  if (v <= 0.f)
    return 0;
  if (v >= 1.f)
    return 255;
  const int idx = int(v * 4095.f);
  uint8_t k = g_srgb_encode.lo[idx];
  const uint8_t hi = g_srgb_encode.hi[idx];
  while (k < hi && v >= g_srgb_encode.thresh[k])
    ++k;
  return k;
}
