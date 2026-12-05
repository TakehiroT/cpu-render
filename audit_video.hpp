// master-check / flicker 向けの並列映像品質計測（黒コマ・白飛び・空間ハイパス輝度・2階差分RMS）。
#pragma once
#include "parallel.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" int audit_rgb_frame(const uint8_t *rgb, int w, int h,
                               float black_level, float white_level,
                               float *out_high, double *out_black_frac,
                               double *out_white_frac) {
  if (!rgb || !out_high || !out_black_frac || !out_white_frac || w < 1 || h < 1)
    return -1;
  try {
    const size_t n = size_t(w) * size_t(h);
    static thread_local std::vector<float> lum_buf;
    if (lum_buf.size() < n)
      lum_buf.resize(n);
    float *lum = lum_buf.data();

    const int n_blocks = (h + 7) / 8;
    std::vector<uint64_t> black_counts(static_cast<size_t>(n_blocks), 0);
    std::vector<uint64_t> white_counts(static_cast<size_t>(n_blocks), 0);

    // Pass 1: RGB8 -> float32 luminance + black/white pixel counts
    auto pass1 = [&](size_t b) {
      const int y0 = int(b) * 8;
      const int y1 = std::min(h, y0 + 8);
      uint64_t bc = 0, wc = 0;
      for (int y = y0; y < y1; ++y) {
        const uint8_t *src = rgb + 3 * size_t(y) * size_t(w);
        float *dst = lum + size_t(y) * size_t(w);
        for (int x = 0; x < w; ++x) {
          const uint8_t r = src[3 * x];
          const uint8_t g = src[3 * x + 1];
          const uint8_t bl = src[3 * x + 2];
          const uint8_t mx = std::max({r, g, bl});
          const uint8_t mn = std::min({r, g, bl});
          if (float(mx) <= black_level)
            ++bc;
          if (float(mn) >= white_level)
            ++wc;
          dst[x] = (float(r) * 0.2126f + float(g) * 0.7152f +
                    float(bl) * 0.0722f) /
                   255.f;
        }
      }
      black_counts[b] = bc;
      white_counts[b] = wc;
    };

#ifdef __APPLE__
    if (h >= 32) {
      raster_apply(size_t(n_blocks), &pass1, [](void *p, size_t b) {
        (*static_cast<decltype(pass1) *>(p))(b);
      });
    } else
#endif
    {
      for (int b = 0; b < n_blocks; ++b)
        pass1(size_t(b));
    }

    uint64_t total_black = 0, total_white = 0;
    for (int b = 0; b < n_blocks; ++b) {
      total_black += black_counts[b];
      total_white += white_counts[b];
    }
    *out_black_frac = double(total_black) / double(n);
    *out_white_frac = double(total_white) / double(n);

    // Pass 2: 3x3 edge-padded box filter -> high = lum - mean3x3
    auto pass2 = [&](size_t b) {
      const int y0 = int(b) * 8;
      const int y1 = std::min(h, y0 + 8);
      for (int y = y0; y < y1; ++y) {
        const float *r0 = lum + size_t(std::max(0, y - 1)) * size_t(w);
        const float *r1 = lum + size_t(y) * size_t(w);
        const float *r2 = lum + size_t(std::min(h - 1, y + 1)) * size_t(w);
        float *dst = out_high + size_t(y) * size_t(w);
        if (w == 1) {
          const float m = (r0[0] + r1[0] + r2[0]) * (3.f / 9.f);
          dst[0] = r1[0] - m;
          continue;
        }
        // Left edge x = 0
        {
          const float s = 2.f * (r0[0] + r1[0] + r2[0]) +
                          (r0[1] + r1[1] + r2[1]);
          dst[0] = r1[0] - s / 9.f;
        }
        // Interior 1 .. w-2 (branchless, auto-vectorizable)
        for (int x = 1; x < w - 1; ++x) {
          const float s = (r0[x - 1] + r0[x] + r0[x + 1]) +
                          (r1[x - 1] + r1[x] + r1[x + 1]) +
                          (r2[x - 1] + r2[x] + r2[x + 1]);
          dst[x] = r1[x] - s / 9.f;
        }
        // Right edge x = w - 1
        {
          const int x = w - 1;
          const float s = (r0[x - 1] + r1[x - 1] + r2[x - 1]) +
                          2.f * (r0[x] + r1[x] + r2[x]);
          dst[x] = r1[x] - s / 9.f;
        }
      }
    };

#ifdef __APPLE__
    if (h >= 32) {
      raster_apply(size_t(n_blocks), &pass2, [](void *p, size_t b) {
        (*static_cast<decltype(pass2) *>(p))(b);
      });
    } else
#endif
    {
      for (int b = 0; b < n_blocks; ++b)
        pass2(size_t(b));
    }
    return 0;
  } catch (const std::bad_alloc &) {
    return -1;
  }
}

extern "C" int audit_edge_rms(const float *curr_high, const float *prev_high,
                              float *prev_diff, int n, int has_prev_diff,
                              double *out_rms) {
  if (!curr_high || !prev_high || !prev_diff || !out_rms || n < 1)
    return -1;
  try {
    constexpr int kChunk = 16384;
    const int n_blocks = (n + kChunk - 1) / kChunk;
    std::vector<double> sums(static_cast<size_t>(n_blocks), 0.0);

    auto run = [&](size_t b) {
      const int i0 = int(b) * kChunk;
      const int i1 = std::min(n, i0 + kChunk);
      double acc = 0.0;
      if (has_prev_diff) {
        for (int i = i0; i < i1; ++i) {
          const float diff = curr_high[i] - prev_high[i];
          const float res = diff - prev_diff[i];
          prev_diff[i] = diff;
          acc += double(res) * double(res);
        }
      } else {
        for (int i = i0; i < i1; ++i) {
          prev_diff[i] = curr_high[i] - prev_high[i];
        }
      }
      sums[b] = acc;
    };

#ifdef __APPLE__
    if (n >= kChunk * 2) {
      raster_apply(size_t(n_blocks), &run, [](void *p, size_t b) {
        (*static_cast<decltype(run) *>(p))(b);
      });
    } else
#endif
    {
      for (int b = 0; b < n_blocks; ++b)
        run(size_t(b));
    }

    if (has_prev_diff) {
      double total = 0.0;
      for (int b = 0; b < n_blocks; ++b)
        total += sums[b];
      *out_rms = std::sqrt(total / double(n));
    } else {
      *out_rms = -1.0;
    }
    return 0;
  } catch (const std::bad_alloc &) {
    return -1;
  }
}
