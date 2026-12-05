// HDR の光散乱・レンズ効果・色補正。各パスの入力は並列処理中は読み取り専用。
#pragma once
#include "post.hpp"
#include <limits>

namespace post {
template <class Fn> void rows_sized(int width, int height, const Fn &fn) {
#ifdef __APPLE__
  if (height >= 32 && size_t(width) * size_t(height) >= 32768) {
    raster_apply(size_t((height + 7) / 8), const_cast<Fn *>(&fn),
                 [](void *ptr, size_t block) {
                   (*static_cast<const Fn *>(ptr))(int(block * 8));
                 });
    return;
  }
#endif
  (void)width;
  for (int y = 0; y < height; y += 8)
    fn(y);
}

struct Level {
  int w = 0, h = 0;
  std::vector<float> data;
  Level() = default;
  Level(int w, int h) : w(w), h(h), data(size_t(w) * h * 3) {}
  void resize(int nw, int nh) {
    w = nw;
    h = nh;
    const size_t need = size_t(nw) * nh * 3;
    if (data.size() < need)
      data.resize(need);
  }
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
  rows_sized(dst.w, dst.h, [&](int first) {
    for (int y = first; y < std::min(dst.h, first + 8); ++y) {
      int y0 = 2 * y, y1 = std::min(y0 + 1, h - 1);
      const float *row0 = src + 3 * size_t(y0) * w;
      const float *row1 = src + 3 * size_t(y1) * w;
      float *out = dst.data.data() + 3 * size_t(y) * dst.w;
      for (int x = 0; x < dst.w; ++x) {
        int x0 = 2 * x, x1 = std::min(x0 + 1, w - 1);
        const float *p00 = row0 + 3 * x0, *p01 = row0 + 3 * x1;
        const float *p10 = row1 + 3 * x0, *p11 = row1 + 3 * x1;
        float *p = out + 3 * x;
        for (int c = 0; c < 3; ++c)
          p[c] = .25 * (double(p00[c]) + p01[c] + p10[c] + p11[c]);
      }
    }
  });
}

inline void scatter(float *dst, int w, int h, const Level &level,
                    float amount) {
  float sx = float(level.w) / w, sy = float(level.h) / h;
  const double amt = double(amount);
  struct XTap {
    int x0, x1;
    double dx;
  };
  static thread_local std::vector<XTap> xtaps;
  xtaps.resize(size_t(w));
  for (int x = 0; x < w; ++x) {
    const float fx = (x + .5f) * sx - .5f;
    const int ix = int(std::floor(fx));
    xtaps[x] = {std::clamp(ix, 0, level.w - 1) * 3,
                std::clamp(ix + 1, 0, level.w - 1) * 3, double(fx - ix)};
  }
  const XTap *xt = xtaps.data();
  rows_sized(w, h, [&](int first) {
    for (int y = first; y < std::min(h, first + 8); ++y) {
      const float fy = (y + .5f) * sy - .5f;
      const int iy = int(std::floor(fy));
      const double dy = fy - iy;
      const int y0 = std::clamp(iy, 0, level.h - 1);
      const int y1 = std::clamp(iy + 1, 0, level.h - 1);
      const float *lrow0 = level.data.data() + 3 * size_t(y0) * level.w;
      const float *lrow1 = level.data.data() + 3 * size_t(y1) * level.w;
      float *out = dst + 3 * size_t(y) * w;
      for (int x = 0; x < w; ++x) {
        const XTap &t = xt[x];
        const float *a = lrow0 + t.x0, *b = lrow0 + t.x1;
        const float *c = lrow1 + t.x0, *d = lrow1 + t.x1;
        const double dx = t.dx;
        float *p = out + 3 * x;
        for (int k = 0; k < 3; ++k) {
          const double top = a[k] + dx * (double(b[k]) - a[k]);
          const double bottom = c[k] + dx * (double(d[k]) - c[k]);
          const float blur = float(top + dy * (bottom - top));
          p[k] = float(p[k] + amt * (double(blur) - p[k]));
        }
      }
    }
  });
}

inline void streak(Level &level, float separation, std::vector<float> &out) {
  const size_t need = size_t(level.w) * level.h * 3;
  if (out.size() < need)
    out.resize(need);
  rows_sized(level.w, level.h, [&](int first) {
    for (int y = first; y < std::min(level.h, first + 8); ++y)
      for (int x = 0; x < level.w; ++x) {
        std::array<double, 3> value{};
        for (int k = -2; k <= 2; ++k) {
          RGB tap = level.sample(x + k * separation, float(y));
          for (int c = 0; c < 3; ++c)
            value[c] += double(tap[c]) * (3 - std::abs(k)) / 9.0;
        }
        float *dst = out.data() + 3 * (size_t(y) * level.w + x);
        for (int c = 0; c < 3; ++c)
          dst[c] = float(value[c]);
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
    static thread_local std::vector<post::Level> pyramid;
    static thread_local std::vector<float> streak_buf;
    int depth = 0;
    int sw = w, sh = h;
    const float *src = rgb;
    for (int i = 0; i < count && (sw > 1 || sh > 1); ++i) {
      if (int(pyramid.size()) <= depth)
        pyramid.emplace_back();
      auto &dst = pyramid[depth];
      dst.resize((sw + 1) / 2, (sh + 1) / 2);
      post::downsample(src, sw, sh, dst);
      src = dst.data.data();
      sw = dst.w;
      sh = dst.h;
      ++depth;
    }
    if (depth == 0)
      return 0;
    if (streak > 0)
      post::streak(pyramid[depth - 1], streak * pyramid[depth - 1].w * .25f,
                   streak_buf);
    for (int i = depth - 1; i > 0; --i) {
      auto &dst = pyramid[i - 1];
      float mix = i == count - 1 ? std::clamp(levels - i, 0.f, 1.f) : 1.f;
      // 半径が段の境界を越えても、両側の候補に同じ画面幅のストリークを残す。
      if (streak > 0 && mix < 1.f)
        post::streak(dst, streak * dst.w * .25f, streak_buf);
      post::scatter(dst.data.data(), dst.w, dst.h, pyramid[i], mix);
    }
    post::scatter(rgb, w, h, pyramid[0],
                  strength * std::min(1.f, radius * h));
    return 0;
  } catch (const std::bad_alloc &) {
    return -1;
  }
}

extern "C" void post_grade(float *rgb, int w, int h, const float *lift,
                           const float *gamma, const float *gain,
                           float saturation) {
  const double inv_gamma[3] = {1.0 / gamma[0], 1.0 / gamma[1], 1.0 / gamma[2]};
  const bool unit_gamma[3] = {gamma[0] == 1.f, gamma[1] == 1.f, gamma[2] == 1.f};
  post::rows(h, [&](int first) {
    for (int i = first * w; i < std::min(h, first + 8) * w; ++i) {
      float *p = rgb + 3 * size_t(i);
      constexpr double limit = std::numeric_limits<float>::max();
      double graded[3];
      for (int c = 0; c < 3; ++c) {
        double v = std::max(0.0, (double(p[c]) + lift[c]) * gain[c]);
        graded[c] =
            std::min(limit, unit_gamma[c] ? v : std::pow(v, inv_gamma[c]));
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
  const int stride[3] = {3, 3 * n,
                         3 * n * n}; // .cube は赤のインデックスが最も速く変わる。
  const double span[3] = {double(high[0]) - low[0], double(high[1]) - low[1],
                          double(high[2]) - low[2]};
  post::rows(h, [&](int first) {
    for (int i = first * w; i < std::min(h, first + 8) * w; ++i) {
      float *p = rgb + 3 * size_t(i), frac[3];
      int offset = 0, order[3] = {0, 1, 2};
      for (int c = 0; c < 3; ++c) {
        float u = float(post::unit((double(p[c]) - low[c]) / span[c]) * (n - 1));
        int base = std::min(int(u), n - 2);
        frac[c] = u - base;
        offset += base * stride[c];
      }
      if (frac[order[1]] > frac[order[0]])
        std::swap(order[0], order[1]);
      if (frac[order[2]] > frac[order[1]]) {
        std::swap(order[1], order[2]);
        if (frac[order[1]] > frac[order[0]])
          std::swap(order[0], order[1]);
      }
      for (int c = 0; c < 3; ++c) {
        int prev = offset + c;
        double v = table[prev];
        for (int axis : order) {
          int next = prev + stride[axis];
          v += frac[axis] * (double(table[next]) - table[prev]);
          prev = next;
        }
        p[c] = float(v);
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
            auto at = [&](int a, int b) {
              return source[3 * (size_t(b) * w + a) + c];
            };
            v = float((1 - fy) * ((1 - fx) * at(ix, iy) + fx * at(jx, iy)) +
                      fy * ((1 - fx) * at(ix, jy) + fx * at(jx, jy)));
          }
          p[c] = std::max(0.f, v * gain + noise);
        }
      }
  });
}

// 連続するピクセル独立ポスト処理（grade / tone / lut / lens(fringe==0) / fade / encode）を
// 1パスの融合ループで実行し、HDRバッファへのメモリ往復を削減する。
// 各ステップの演算順・丸めは個別関数と完全に同一。
struct PostPixelOp {
  int32_t kind;    // 1: grade, 2: tone, 3: lut, 4: lens (fringe==0), 5: fade
  int32_t i0;      // tone: neutral, lut: size
  uint32_t u0, u1; // lens: seed, frame
  float f0, f1;    // grade: saturation / tone: scale / lens: vignette, grain / fade: factor
  const float *p0, *p1, *p2; // grade: lift,gamma,gain / lut: table,low,high
};

extern "C" void post_pixel_chain(float *hdr, uint8_t *rgb, int w, int h,
                                 const PostPixelOp *ops, int num_ops,
                                 int do_encode, int dither, uint32_t seed,
                                 uint32_t frame) {
  // ステージ単位の不変パラメータを事前に展開
  struct PreparedOp {
    int kind;
    int i0;
    uint32_t u0, u1;
    float f0, f1;
    const float *p0, *p1, *p2;
    double inv_gamma[3];
    bool unit_gamma[3];
    int stride[3];
    double span[3];
  };
  constexpr int kMaxChain = 16;
  PreparedOp pop[kMaxChain];
  const int nops = std::min(num_ops, kMaxChain);
  for (int o = 0; o < nops; ++o) {
    const PostPixelOp &s = ops[o];
    PreparedOp &d = pop[o];
    d.kind = s.kind;
    d.i0 = s.i0;
    d.u0 = s.u0;
    d.u1 = s.u1;
    d.f0 = s.f0;
    d.f1 = s.f1;
    d.p0 = s.p0;
    d.p1 = s.p1;
    d.p2 = s.p2;
    if (s.kind == 1) {
      for (int c = 0; c < 3; ++c) {
        d.inv_gamma[c] = 1.0 / s.p1[c];
        d.unit_gamma[c] = (s.p1[c] == 1.f);
      }
    } else if (s.kind == 3) {
      const int n = s.i0;
      d.stride[0] = 3;
      d.stride[1] = 3 * n;
      d.stride[2] = 3 * n * n;
      for (int c = 0; c < 3; ++c)
        d.span[c] = double(s.p2[c]) - s.p1[c];
    }
  }

  uint32_t bn_x_off = 0, bn_y_off = 0;
  if (do_encode && dither == 2) {
    uint32_t h0 = seed ^ frame * 0x9e3779b9u;
    h0 ^= h0 >> 16;
    h0 *= 0x7feb352du;
    h0 ^= h0 >> 15;
    bn_x_off = h0;
    bn_y_off = h0 >> 6;
  }

  const bool write_hdr = (do_encode != 1);
  const bool emit_rgb = (do_encode != 0);
  post::rows(h, [&](int first) {
    const int y_end = std::min(h, first + 8);
    constexpr double limit = std::numeric_limits<float>::max();
    for (int y = first; y < y_end; ++y) {
      const float dy = (y + .5f) / h - .5f;
      const float dy2 = dy * dy;
      float *hrow = hdr + 3 * size_t(y) * size_t(w);
      uint8_t *drow = emit_rgb ? (rgb + 3 * size_t(y) * size_t(w)) : nullptr;
      const uint16_t *bn_row =
          (emit_rgb && dither == 2)
              ? (blue_noise_rank + ((uint32_t(y) + bn_y_off) & 63u) * 64u)
              : nullptr;
      for (int x = 0; x < w; ++x) {
        float *hp = hrow + 3 * size_t(x);
        float p[3] = {hp[0], hp[1], hp[2]};
        for (int o = 0; o < nops; ++o) {
          const PreparedOp &op = pop[o];
          if (op.kind == 1) { // grade
            double graded[3];
            for (int c = 0; c < 3; ++c) {
              const double v = std::max(0.0, (double(p[c]) + op.p0[c]) * op.p2[c]);
              graded[c] = std::min(
                  limit, op.unit_gamma[c] ? v : std::pow(v, op.inv_gamma[c]));
            }
            const double lum =
                .2126 * graded[0] + .7152 * graded[1] + .0722 * graded[2];
            for (int c = 0; c < 3; ++c)
              p[c] = float(std::clamp(
                  graded[c] + (op.f0 - 1.0) * (graded[c] - lum), -limit, limit));
          } else if (op.kind == 2) { // tone
            for (int c = 0; c < 3; ++c)
              p[c] = float(std::clamp(double(p[c]) * op.f0, 0.0, limit));
            if (op.i0)
              post::neutral(p);
            else
              for (int c = 0; c < 3; ++c)
                p[c] = std::min(p[c], 1.f);
          } else if (op.kind == 3) { // lut
            const int n = op.i0;
            const float *table = op.p0;
            const float *low = op.p1;
            float frac[3];
            int offset = 0, order[3] = {0, 1, 2};
            for (int c = 0; c < 3; ++c) {
              const float u =
                  float(post::unit((double(p[c]) - low[c]) / op.span[c]) * (n - 1));
              const int base = std::min(int(u), n - 2);
              frac[c] = u - base;
              offset += base * op.stride[c];
            }
            if (frac[order[1]] > frac[order[0]])
              std::swap(order[0], order[1]);
            if (frac[order[2]] > frac[order[1]]) {
              std::swap(order[1], order[2]);
              if (frac[order[1]] > frac[order[0]])
                std::swap(order[0], order[1]);
            }
            for (int c = 0; c < 3; ++c) {
              int prev = offset + c;
              double v = table[prev];
              for (int axis : order) {
                const int next = prev + op.stride[axis];
                v += frac[axis] * (double(table[next]) - table[prev]);
                prev = next;
              }
              p[c] = float(v);
            }
          } else if (op.kind == 4) { // lens (fringe == 0)
            const float dx = (x + .5f) / w - .5f;
            const float r = 2.f * (dx * dx + dy2);
            const float gain = 1.f - op.f0 * r;
            const float noise =
                op.f1 ? op.f1 * post::random_centered(op.u0, op.u1, x, y) : 0.f;
            for (int c = 0; c < 3; ++c)
              p[c] = std::max(0.f, p[c] * gain + noise);
          } else if (op.kind == 5) { // mastering fade
            p[0] *= op.f0;
            p[1] *= op.f0;
            p[2] *= op.f0;
          }
        }
        if (write_hdr) {
          hp[0] = p[0];
          hp[1] = p[1];
          hp[2] = p[2];
        }
        if (emit_rgb) {
          uint8_t *dst = drow + 3 * size_t(x);
          if (!dither) {
            dst[0] = linear_to_srgb_u8(post::unitf(p[0]));
            dst[1] = linear_to_srgb_u8(post::unitf(p[1]));
            dst[2] = linear_to_srgb_u8(post::unitf(p[2]));
          } else if (dither == 2) {
            const float noise =
                (float(bn_row[(uint32_t(x) + bn_x_off) & 63u]) + .5f) / 4096.f -
                .5f;
            dst[0] = post::dither_linear_to_srgb_u8(post::unitf(p[0]), noise);
            dst[1] = post::dither_linear_to_srgb_u8(post::unitf(p[1]), noise);
            dst[2] = post::dither_linear_to_srgb_u8(post::unitf(p[2]), noise);
          } else {
            const float noise = post::random_centered(seed, frame, x, y);
            dst[0] = post::dither_linear_to_srgb_u8(post::unitf(p[0]), noise);
            dst[1] = post::dither_linear_to_srgb_u8(post::unitf(p[1]), noise);
            dst[2] = post::dither_linear_to_srgb_u8(post::unitf(p[2]), noise);
          }
        }
      }
    }
  });
}
