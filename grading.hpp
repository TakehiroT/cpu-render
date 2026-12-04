// HDR の光散乱・レンズ効果・色補正。各パスの入力は並列処理中は読み取り専用。
#pragma once
#include "post.hpp"
#include <limits>

namespace post {
struct Level {
  int w, h;
  std::vector<float> data;
  Level(int w, int h) : w(w), h(h), data(size_t(w) * h * 3) {}
  const float *at(int x, int y) const {
    return data.data() +
           3 * (size_t(std::clamp(y, 0, h - 1)) * w + std::clamp(x, 0, w - 1));
  }
  RGB sample(float x, float y) const {
    int ix = int(std::floor(x)), iy = int(std::floor(y));
    double dx = x - ix, dy = y - iy;
    const float *a = at(ix, iy), *b = at(ix + 1, iy), *c = at(ix, iy + 1),
                *d = at(ix + 1, iy + 1);
    RGB v;
    for (int k = 0; k < 3; ++k) {
      const double top = a[k] + dx * (double(b[k]) - a[k]);
      const double bottom = c[k] + dx * (double(d[k]) - c[k]);
      v[k] = float(top + dy * (bottom - top));
    }
    return v;
  }
};

inline void downsample(const float *src, int w, int h, Level &dst) {
  rows(dst.h, [&](int first) {
    for (int y = first; y < std::min(dst.h, first + 8); ++y) {
      int y0 = 2 * y, y1 = std::min(y0 + 1, h - 1);
      for (int x = 0; x < dst.w; ++x) {
        int x0 = 2 * x, x1 = std::min(x0 + 1, w - 1);
        float *p = dst.data.data() + 3 * (size_t(y) * dst.w + x);
        for (int c = 0; c < 3; ++c)
          p[c] =
              .25 * (double(src[3 * (y0 * w + x0) + c]) + src[3 * (y0 * w + x1) + c] +
                      src[3 * (y1 * w + x0) + c] + src[3 * (y1 * w + x1) + c]);
      }
    }
  });
}

inline void scatter(float *dst, int w, int h, const Level &level,
                    float amount) {
  float sx = float(level.w) / w, sy = float(level.h) / h;
  rows(h, [&](int first) {
    for (int y = first; y < std::min(h, first + 8); ++y)
      for (int x = 0; x < w; ++x) {
        RGB blur = level.sample((x + .5f) * sx - .5f, (y + .5f) * sy - .5f);
        float *p = dst + 3 * (size_t(y) * w + x);
        for (int c = 0; c < 3; ++c)
          p[c] = float(p[c] + double(amount) * (double(blur[c]) - p[c]));
      }
  });
}

inline void streak(Level &level, float separation) {
  auto out = level.data;
  rows(level.h, [&](int first) {
    for (int y = first; y < std::min(level.h, first + 8); ++y)
      for (int x = 0; x < level.w; ++x) {
        std::array<double, 3> value{};
        for (int k = -2; k <= 2; ++k) {
          RGB tap = level.sample(x + k * separation, float(y));
          for (int c = 0; c < 3; ++c)
            value[c] += double(tap[c]) * (3 - std::abs(k)) / 9.0;
        }
        std::copy(value.begin(), value.end(),
                  out.begin() + 3 * (size_t(y) * level.w + x));
      }
  });
  level.data.swap(out);
}
} // namespace post

extern "C" int post_bloom(float *rgb, int w, int h, float radius,
                          float strength, float streak) {
  if (strength == 0 || radius == 0)
    return 0;
  try {
    // 半径を画面高の比で受け取り、最後の2段を連続的に混合する。
    const float levels = std::max(0.f, std::log2(std::max(1.f, radius * h)));
    int count = std::max(1, int(std::ceil(levels)));
    std::vector<post::Level> pyramid;
    int sw = w, sh = h;
    const float *src = rgb;
    for (int i = 0; i < count && (sw > 1 || sh > 1); ++i) {
      pyramid.emplace_back((sw + 1) / 2, (sh + 1) / 2);
      auto &dst = pyramid.back();
      post::downsample(src, sw, sh, dst);
      src = dst.data.data();
      sw = dst.w;
      sh = dst.h;
    }
    if (pyramid.empty())
      return 0;
    if (streak > 0)
      post::streak(pyramid.back(), streak * pyramid.back().w * .25f);
    for (int i = int(pyramid.size()) - 1; i > 0; --i) {
      auto &dst = pyramid[i - 1];
      float mix = i == count - 1 ? std::clamp(levels - i, 0.f, 1.f) : 1.f;
      // 半径が段の境界を越えても、両側の候補に同じ画面幅のストリークを残す。
      if (streak > 0 && mix < 1.f)
        post::streak(dst, streak * dst.w * .25f);
      post::scatter(dst.data.data(), dst.w, dst.h, pyramid[i], mix);
    }
    post::scatter(rgb, w, h, pyramid.front(),
                  strength * std::min(1.f, radius * h));
    return 0;
  } catch (const std::bad_alloc &) {
    return -1;
  }
}

extern "C" void post_grade(float *rgb, int w, int h, const float *lift,
                           const float *gamma, const float *gain,
                           float saturation) {
  post::rows(h, [&](int first) {
    for (int i = first * w; i < std::min(h, first + 8) * w; ++i) {
      float *p = rgb + 3 * i;
      constexpr double limit = std::numeric_limits<float>::max();
      double graded[3];
      for (int c = 0; c < 3; ++c) {
        double v = std::max(0.0, (double(p[c]) + lift[c]) * gain[c]);
        graded[c] = std::min(limit, gamma[c] == 1 ? v : std::pow(v, 1.0 / gamma[c]));
      }
      double lum = .2126 * graded[0] + .7152 * graded[1] + .0722 * graded[2];
      for (int c = 0; c < 3; ++c)
        p[c] = float(std::clamp(graded[c] + (saturation - 1.0) * (graded[c] - lum),
                                -limit, limit));
    }
  });
}

extern "C" void post_lut(float *rgb, int w, int h, const float *table, int n,
                         const float *low, const float *high) {
  post::rows(h, [&](int first) {
    const int stride[3] = {
        3, 3 * n, 3 * n * n}; // .cube は赤のインデックスが最も速く変わる。
    for (int i = first * w; i < std::min(h, first + 8) * w; ++i) {
      float *p = rgb + 3 * i, frac[3];
      int offset = 0, order[3] = {0, 1, 2};
      for (int c = 0; c < 3; ++c) {
        float u = post::unit((double(p[c]) - low[c]) / (double(high[c]) - low[c])) * (n - 1);
        int base = std::min(int(u), n - 2);
        frac[c] = u - base;
        offset += base * stride[c];
      }
      std::sort(order, order + 3,
                [&](int a, int b) { return frac[a] > frac[b]; });
      for (int c = 0; c < 3; ++c) {
        int prev = offset + c;
        double v = table[prev];
        for (int axis : order) {
          int next = prev + stride[axis];
          v += frac[axis] * (double(table[next]) - table[prev]);
          prev = next;
        }
        p[c] = v;
      }
    }
  });
}

extern "C" void post_lens(float *rgb, int w, int h, const float *source,
                          float fringe, float vignette, float grain,
                          uint32_t seed, uint32_t frame) {
  post::rows(h, [&](int first) {
    for (int y = first; y < std::min(h, first + 8); ++y)
      for (int x = 0; x < w; ++x) {
        float dx = (x + .5f) / w - .5f, dy = (y + .5f) / h - .5f;
        float r = 2 * (dx * dx + dy * dy), gain = 1 - vignette * r;
        float noise = grain * post::random_centered(seed, frame, x, y);
        float *p = rgb + 3 * (size_t(y) * w + x);
        for (int c = 0; c < 3; ++c) {
          float v = p[c];
          if (source && c != 1) {
            float shift = (1 - c) * fringe * r;
            float sx = std::clamp(x + dx * w * shift, 0.f, float(w - 1));
            float sy = std::clamp(y + dy * h * shift, 0.f, float(h - 1));
            int ix = int(sx), iy = int(sy), jx = std::min(ix + 1, w - 1),
                jy = std::min(iy + 1, h - 1);
            double fx = sx - ix, fy = sy - iy;
            auto at = [&](int a, int b) { return source[3 * (b * w + a) + c]; };
            v = (1 - fy) * ((1 - fx) * at(ix, iy) + fx * at(jx, iy)) +
                fy * ((1 - fx) * at(ix, jy) + fx * at(jx, jy));
          }
          p[c] = std::max(0.f, v * gain + noise);
        }
      }
  });
}
