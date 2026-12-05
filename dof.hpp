// 薄レンズの符号付き錯乱円を使い、リニアHDRの前景・背景を別々に集める。
#pragma once
#include "post.hpp"

namespace dof {
using post::RGB;
struct Layer {
  RGB color{};
  float radius = 0;
  float coverage = 0;
};
struct Pair {
  Layer near, far;
};
struct Filtered {
  RGB near{}, far{};
  float alpha = 0;
};
struct Tap {
  float x, y;
};
constexpr Tap disk[] = {
    {0, 0},         {.32f, .14f},   {-.19f, .41f},  {-.35f, -.25f},
    {.26f, -.47f},  {.69f, .03f},   {.34f, .62f},   {-.49f, .57f},
    {-.73f, -.16f}, {-.15f, -.72f}, {.60f, -.54f},  {.91f, .29f},
    {.08f, .95f},   {-.86f, .39f},  {-.53f, -.83f}, {.51f, -.83f}};
inline void add(RGB &sum, const float *rgb, float weight) {
  for (int c = 0; c < 3; ++c)
    sum[c] += rgb[c] * weight;
}
inline void normalize(RGB &rgb, float weight) {
  if (weight > 0)
    for (float &v : rgb)
      v /= weight;
}
} // namespace dof

// radius = slope * (NDC深度 - 合焦面のNDC)。前景は負、背景は正。
extern "C" int post_dof(float *hdr, const float *depth, int width, int height,
                        float slope, float focus_ndc, float maximum) {
  using namespace dof;
  try {
    const int w = (width + 1) / 2, h = (height + 1) / 2;
    static thread_local std::vector<Pair> storage;
    static thread_local std::vector<Filtered> scratch;
    storage.resize(size_t(w) * h);
    scratch.resize(size_t(w) * h);
    Pair *layers = storage.data();
    Filtered *filtered = scratch.data();
    auto radius = [&](float z) {
      return std::clamp(slope * (z - focus_ndc), -maximum, maximum);
    };
    post::rows(h, [&](int y0) {
      for (int y = y0; y < std::min(y0 + 8, h); ++y)
        for (int x = 0; x < w; ++x) {
          Pair p{};
          int count = 0;
          for (int yy = 2 * y; yy < std::min(2 * y + 2, height); ++yy)
            for (int xx = 2 * x; xx < std::min(2 * x + 2, width); ++xx) {
              const int i = yy * width + xx;
              const float r = radius(depth[i]);
              Layer &l = r < -.5f ? p.near : p.far;
              add(l.color, hdr + 3 * i, 1);
              l.coverage += 1;
              l.radius = std::max(l.radius, std::abs(r));
              ++count;
            }
          for (Layer *l : {&p.near, &p.far}) {
            normalize(l->color, l->coverage);
            l->coverage /= count;
          }
          layers[y * w + x] = p;
        }
    });
    const int reach = int(std::ceil(maximum * .5f));
    post::rows(h, [&](int y0) {
      for (int y = y0; y < std::min(y0 + 8, h); ++y)
        for (int x = 0; x < w; ++x) {
          const Pair &center = layers[y * w + x];
          Filtered out{};
          float far_weight = 0, near_weight = 0;
          float near_radius = center.near.radius;
          // 注視面の隣にある前ボケも拾う。9点で近傍の探索半径を決める。
          for (int oy : {-reach, 0, reach})
            for (int ox : {-reach, 0, reach}) {
              const int k = std::clamp(y + oy, 0, h - 1) * w +
                            std::clamp(x + ox, 0, w - 1);
              near_radius = std::max(near_radius, layers[k].near.radius);
            }
          auto lookup = [&](Tap t, float r) {
            const int xx =
                std::clamp(int(std::floor(x + .5f + t.x * r * .5f)), 0, w - 1);
            const int yy =
                std::clamp(int(std::floor(y + .5f + t.y * r * .5f)), 0, h - 1);
            return yy * w + xx;
          };
          if (center.far.radius > .5f) {
            for (auto t : disk) {
              const Layer &l = layers[lookup(t, center.far.radius)].far;
              const float weight =
                  l.coverage * (l.radius + .75f >= center.far.radius * .5f);
              add(out.far, l.color.data(), weight);
              far_weight += weight;
            }
            normalize(out.far, far_weight);
          }
          if (far_weight == 0)
            out.far = center.far.color;
          if (near_radius > .5f) {
            for (auto t : disk) {
              const Layer &l = layers[lookup(t, near_radius)].near;
              const float d2 =
                  (t.x * t.x + t.y * t.y) * near_radius * near_radius;
              const float weight =
                  l.coverage * (d2 <= (l.radius + .5f) * (l.radius + .5f));
              add(out.near, l.color.data(), weight);
              near_weight += weight;
            }
            normalize(out.near, near_weight);
            out.alpha = near_weight / std::size(disk);
          }
          filtered[y * w + x] = out;
        }
    });
    post::rows(height, [&](int y0) {
      for (int y = y0; y < std::min(y0 + 8, height); ++y)
        for (int x = 0; x < width; ++x) {
          const int i = y * width + x;
          const float r = radius(depth[i]);
          const int ax = std::max(0, (x - 1) / 2),
                    ay = std::max(0, (y - 1) / 2);
          const int bx = std::min(w - 1, (x + 1) / 2),
                    by = std::min(h - 1, (y + 1) / 2);
          const float fx = x % 2 ? .25f : .75f, fy = y % 2 ? .25f : .75f;
          const int xs[2] = {ax, bx}, ys[2] = {ay, by};
          RGB far{}, near{};
          float alpha = 0, far_weight = 0;
          for (int sy = 0; sy < 2; ++sy)
            for (int sx = 0; sx < 2; ++sx) {
              const int k = ys[sy] * w + xs[sx];
              const Filtered &b = filtered[k];
              const float weight = (sx ? fx : 1 - fx) * (sy ? fy : 1 - fy);
              add(near, b.near.data(), weight * b.alpha);
              alpha += weight * b.alpha;
              const float wf = weight * layers[k].far.coverage;
              add(far, b.far.data(), wf);
              far_weight += wf;
            }
          float *dst = hdr + 3 * i;
          const float mix = far_weight > 0 ? std::clamp(r - .5f, 0.f, 1.f) : 0;
          if (mix > 0)
            for (int c = 0; c < 3; ++c)
              dst[c] += mix * (far[c] / far_weight - dst[c]);
          if (alpha > 0)
            for (int c = 0; c < 3; ++c)
              dst[c] = dst[c] * (1 - alpha) + near[c];
        }
    });
    return 0;
  } catch (const std::bad_alloc &) {
    return -1;
  }
}
