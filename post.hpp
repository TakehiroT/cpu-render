// リニア RGB をタイル内で解決し、独立した行ごとにポスト処理する。
#pragma once
#include "parallel.hpp"
#include "srgb_encode.hpp"
#include "blue_noise.hpp"
#include <limits>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace post {
using RGB = std::array<float, 3>;

// 後続の整数変換では、極端なグレードで生じた非有限値も範囲内に収める。
inline double unit(double v) { return std::min(1.0, std::max(0.0, v)); }
inline float unitf(float v) { return !(v > 0.f) ? 0.f : (v > 1.f ? 1.f : v); }

template <class Fn> void rows(int height, const Fn &fn) {
#ifdef __APPLE__
  if (height >= 32) {
    raster_apply(size_t((height + 7) / 8),
                     const_cast<Fn *>(&fn), [](void *ptr, size_t block) {
                       (*static_cast<const Fn *>(ptr))(int(block * 8));
                     });
    return;
  }
#endif
  for (int y = 0; y < height; y += 8)
    fn(y);
}

inline void resolve(float *out, const float *src, int sample_width, int ss,
                    bool karis) {
  for (int x = 0; x < sample_width / ss; ++x) {
    std::array<double, 3> sum{};
    double weights = 0.0;
    for (int y = 0; y < ss; ++y) {
      const float *p = src + 3 * (y * sample_width + x * ss);
      for (int s = 0; s < ss; ++s, p += 3) {
        const double w =
            karis ? 1.0 / (1.0 + std::max({0.f, p[0], p[1], p[2]})) : 1.0;
        for (int c = 0; c < 3; ++c)
          sum[c] += w * p[c];
        weights += w;
      }
    }
    for (int c = 0; c < 3; ++c)
      out[3 * x + c] = sum[c] / weights;
  }
}

inline float random_centered(uint32_t seed, uint32_t frame, int x, int y) {
  uint32_t h = seed ^ frame * 0x9e3779b9u ^ uint32_t(x) * 0x85ebca6bu ^
               uint32_t(y) * 0xc2b2ae35u;
  h ^= h >> 16;
  h *= 0x7feb352du;
  h ^= h >> 15;
  h *= 0x846ca68bu;
  h ^= h >> 16;
  return float(h >> 8) * (1.f / 16777216.f) - .5f;
}

// 空間的に低周波を抑えたランクをフレームごとに平行移動し、履歴を持たず参照する。
inline float blue_noise(uint32_t seed, uint32_t frame, int x, int y) {
  uint32_t h = seed ^ frame * 0x9e3779b9u;
  h ^= h >> 16;
  h *= 0x7feb352du;
  h ^= h >> 15;
  const uint32_t xx = (uint32_t(x) + h) & 63u;
  const uint32_t yy = (uint32_t(y) + (h >> 6)) & 63u;
  return (float(blue_noise_rank[yy * 64u + xx]) + .5f) / 4096.f - .5f;
}

// Khronos PBR Neutral のトーンカーブ。ハイライトの最大成分を圧縮する。
inline void neutral(float *p) {
  const float x = std::min({p[0], p[1], p[2]});
  const float offset = x < .08f ? x - 6.25f * x * x : .04f;
  for (int c = 0; c < 3; ++c)
    p[c] -= offset;
  const float peak = std::max({p[0], p[1], p[2]});
  if (peak < .76f)
    return;
  const float compressed = 1.f - .24f * .24f / (peak + .24f - .76f);
  const float mix = 1.f - 1.f / (1.f + .15f * (peak - compressed));
  for (int c = 0; c < 3; ++c)
    p[c] = (1.f - mix) * p[c] * (compressed / peak) + mix * compressed;
}
struct DitherSrgbLut {
  static constexpr int kN = 4096;
  // sqrt(v) 軸で 4096 分割した (sRGB * 255) テーブル。全区間 [0.0031308, 1] で最大補間誤差 < 1e-5 LSB。
  float s255[kN + 1];
  DitherSrgbLut() {
    for (int i = 0; i <= kN; ++i) {
      const double t = double(i) / double(kN);
      const float v = float(t * t);
      const float s = v <= .0031308f
                          ? 12.92f * v
                          : 1.055f * std::pow(v, 1.f / 2.4f) - .055f;
      s255[i] = s * 255.f;
    }
  }
};
inline const DitherSrgbLut g_dither_srgb_lut;

static inline uint8_t dither_linear_to_srgb_u8(float v, float noise) {
  if (v <= .0031308f) {
    const float s = 12.92f * v;
    return uint8_t(std::clamp(std::nearbyintf(s * 255.f + noise), 0.f, 255.f));
  }
  // sqrt(v) 軸の線形補間は最大誤差 < 1e-5 LSB。安全余裕 5e-4 LSB 外なら nearbyint は厳密 pow と 100% 一致する。
  const float t = std::sqrt(v) * float(DitherSrgbLut::kN);
  const int idx = std::min(int(t), DitherSrgbLut::kN - 1);
  const float frac = t - float(idx);
  const float s255 = g_dither_srgb_lut.s255[idx] +
                     frac * (g_dither_srgb_lut.s255[idx + 1] -
                             g_dither_srgb_lut.s255[idx]);
  const float val = s255 + noise;
  const float rounded = std::nearbyintf(val);
  if (std::fabs(val - rounded) < 0.4995f)
    return uint8_t(std::clamp(rounded, 0.f, 255.f));
  // 半整数境界の極近傍 (<0.1%) のみ厳密な std::pow にフォールバックしビット完全一致を保証する。
  const float s = 1.055f * std::pow(v, 1.f / 2.4f) - .055f;
  return uint8_t(std::clamp(std::nearbyintf(s * 255.f + noise), 0.f, 255.f));
}
} // namespace post

extern "C" void post_encode(const float *hdr, uint8_t *rgb, int w, int h,
                            int dither, uint32_t seed, uint32_t frame) {
  post::rows(h, [&](int first) {
    const int y_end = std::min(h, first + 8);
    if (!dither) {
      for (int y = first; y < y_end; ++y) {
        const size_t row = 3 * size_t(y) * size_t(w);
        const float *src = hdr + row;
        uint8_t *dst = rgb + row;
        const size_t n = 3 * size_t(w);
        for (size_t k = 0; k < n; ++k)
          dst[k] = linear_to_srgb_u8(post::unitf(src[k]));
      }
      return;
    }
    if (dither == 2) {
      uint32_t h0 = seed ^ frame * 0x9e3779b9u;
      h0 ^= h0 >> 16;
      h0 *= 0x7feb352du;
      h0 ^= h0 >> 15;
      const uint32_t x_off = h0;
      const uint32_t y_off = h0 >> 6;
      for (int y = first; y < y_end; ++y) {
        const uint32_t yy = (uint32_t(y) + y_off) & 63u;
        const uint16_t *bn_row = blue_noise_rank + yy * 64u;
        const float *src = hdr + 3 * size_t(y) * size_t(w);
        uint8_t *dst = rgb + 3 * size_t(y) * size_t(w);
        for (int x = 0; x < w; ++x) {
          const float noise =
              (float(bn_row[(uint32_t(x) + x_off) & 63u]) + .5f) / 4096.f - .5f;
          const size_t i = 3 * size_t(x);
          dst[i + 0] = post::dither_linear_to_srgb_u8(post::unitf(src[i + 0]), noise);
          dst[i + 1] = post::dither_linear_to_srgb_u8(post::unitf(src[i + 1]), noise);
          dst[i + 2] = post::dither_linear_to_srgb_u8(post::unitf(src[i + 2]), noise);
        }
      }
      return;
    }
    for (int y = first; y < y_end; ++y) {
      const float *src = hdr + 3 * size_t(y) * size_t(w);
      uint8_t *dst = rgb + 3 * size_t(y) * size_t(w);
      for (int x = 0; x < w; ++x) {
        const float noise = post::random_centered(seed, frame, x, y);
        const size_t i = 3 * size_t(x);
        dst[i + 0] = post::dither_linear_to_srgb_u8(post::unitf(src[i + 0]), noise);
        dst[i + 1] = post::dither_linear_to_srgb_u8(post::unitf(src[i + 1]), noise);
        dst[i + 2] = post::dither_linear_to_srgb_u8(post::unitf(src[i + 2]), noise);
      }
    }
  });
}

extern "C" void post_tone(float *rgb, int w, int h, float scale, int neutral) {
  post::rows(h, [&](int first) {
    for (int i = first * w; i < std::min(h, first + 8) * w; ++i) {
      float *p = rgb + 3 * i;
      for (int c = 0; c < 3; ++c)
        p[c] = float(std::clamp(double(p[c]) * scale, 0.0,
                                double(std::numeric_limits<float>::max())));
      if (neutral)
        post::neutral(p);
      else
        for (int c = 0; c < 3; ++c)
          p[c] = std::min(p[c], 1.f);
    }
  });
}
