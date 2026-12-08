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

namespace dof {
inline Tap remap_polygon(float x, float y, int blades, float bladeness) {
  if (blades < 3 || bladeness <= 0.f)
    return {x, y};
  const float r = std::hypot(x, y);
  if (r <= 1e-6f)
    return {0.f, 0.f};
  constexpr float kPi = 3.14159265358979323846f;
  const float sector = (2.f * kPi) / float(blades);
  const float half_s = kPi / float(blades);
  float phi = std::atan2(y, x);
  if (phi < 0.f)
    phi += 2.f * kPi;
  const float theta = std::fmod(phi, sector) - half_s;
  const float poly_r = std::cos(half_s) / std::max(1e-4f, std::cos(theta));
  const float scale = (1.f - bladeness) + bladeness * poly_r;
  return {x * scale, y * scale};
}

// 最大 64 タップの同心リングカーネルを生成する（決定論・多角形絞り写像済み）。
inline int build_bokeh_kernel(Tap *out, int max_taps, int blades,
                              float bladeness) {
  constexpr float kPi = 3.14159265358979323846f;
  const int target = std::clamp(max_taps <= 0 ? 64 : max_taps, 16, 64);
  const float b = std::clamp(bladeness, 0.f, 1.f);
  int count = 0;
  out[count++] = {0.f, 0.f};
  // リング半径とタップ数: 1 + 7 + 14 + 21 + 21 = 64
  const int rings[4] = {7, 14, 21, 21};
  const float radii[4] = {0.25f, 0.50f, 0.75f, 0.98f};
  for (int ring = 0; ring < 4 && count < target; ++ring) {
    const int n = std::min(rings[ring], target - count);
    const float rad = radii[ring];
    const float phase = float(ring) * 0.37f;
    for (int i = 0; i < n; ++i) {
      const float a = (2.f * kPi * float(i)) / float(n) + phase;
      out[count++] = remap_polygon(rad * std::cos(a), rad * std::sin(a), blades, b);
    }
  }
  return count;
}
} // namespace dof

// 拡張カメラ直結 DOF: 可変最大 64 タップ、合焦タイル早期終了、Near CoC 3x3 タイル膨張、
// 前景ハロー漏れ防止重み saturate(|coc_s| - dist + 1)、3x3 テントフィルタ、多角形ボケ。
extern "C" int post_dof_ex(float *hdr, const float *depth, int width,
                           int height, float slope, float focus_ndc,
                           float maximum, int max_taps, int aperture_blades,
                           float bladeness) {
  using namespace dof;
  if (!hdr || !depth || width <= 0 || height <= 0 || !(maximum > 0.f))
    return 0;
  try {
    const int w = (width + 1) / 2, h = (height + 1) / 2;
    const int tx_cnt = (w + 7) / 8, ty_cnt = (h + 7) / 8;

    static thread_local std::vector<Pair> storage;
    static thread_local std::vector<Filtered> gathered;
    static thread_local std::vector<Filtered> tented;
    static thread_local std::vector<float> tile_max_near;
    static thread_local std::vector<float> tile_max_far;
    static thread_local std::vector<float> tile_dilated_near;

    storage.resize(size_t(w) * h);
    gathered.resize(size_t(w) * h);
    tented.resize(size_t(w) * h);
    tile_max_near.assign(size_t(tx_cnt) * ty_cnt, 0.f);
    tile_max_far.assign(size_t(tx_cnt) * ty_cnt, 0.f);
    tile_dilated_near.assign(size_t(tx_cnt) * ty_cnt, 0.f);

    Pair *layers = storage.data();
    Filtered *filtered = gathered.data();
    Filtered *smoothed = tented.data();
    float *tmax_near = tile_max_near.data();
    float *tmax_far = tile_max_far.data();
    float *tdil_near = tile_dilated_near.data();

    Tap kernel[64];
    const int total_taps =
        build_bokeh_kernel(kernel, max_taps, aperture_blades, bladeness);

    auto radius = [&](float z) {
      return std::clamp(slope * (z - focus_ndc), -maximum, maximum);
    };

    // Pass 1: 半解像度 2x2 分離 + 8x8 タイル最大 CoC 集計
    post::rows(ty_cnt, [&](int ty0) {
      for (int ty = ty0; ty < std::min(ty0 + 8, ty_cnt); ++ty) {
        const int y_beg = ty * 8;
        const int y_end = std::min(y_beg + 8, h);
        for (int tx = 0; tx < tx_cnt; ++tx) {
          const int x_beg = tx * 8;
          const int x_end = std::min(x_beg + 8, w);
          float max_n = 0.f, max_f = 0.f;
          for (int y = y_beg; y < y_end; ++y) {
            for (int x = x_beg; x < x_end; ++x) {
              Pair p{};
              int count = 0;
              for (int yy = 2 * y; yy < std::min(2 * y + 2, height); ++yy)
                for (int xx = 2 * x; xx < std::min(2 * x + 2, width); ++xx) {
                  const int i = yy * width + xx;
                  const float r = radius(depth[i]);
                  Layer &l = r < -.5f ? p.near : p.far;
                  add(l.color, hdr + 3 * i, 1.f);
                  l.coverage += 1.f;
                  l.radius = std::max(l.radius, std::abs(r));
                  ++count;
                }
              for (Layer *l : {&p.near, &p.far}) {
                normalize(l->color, l->coverage);
                l->coverage /= float(count);
              }
              max_n = std::max(max_n, p.near.radius);
              max_f = std::max(max_f, p.far.radius);
              layers[y * w + x] = p;
            }
          }
          tmax_near[size_t(ty) * tx_cnt + tx] = max_n;
          tmax_far[size_t(ty) * tx_cnt + tx] = max_f;
        }
      }
    });

    // Pass 2: Near CoC 3x3（以上）タイル膨張
    const int dilate_r = std::max(1, int(std::ceil((maximum * 0.5f) / 8.f)));
    for (int ty = 0; ty < ty_cnt; ++ty) {
      for (int tx = 0; tx < tx_cnt; ++tx) {
        float mn = 0.f;
        for (int dy = -dilate_r; dy <= dilate_r; ++dy) {
          const int ny = std::clamp(ty + dy, 0, ty_cnt - 1);
          for (int dx = -dilate_r; dx <= dilate_r; ++dx) {
            const int nx = std::clamp(tx + dx, 0, tx_cnt - 1);
            mn = std::max(mn, tmax_near[size_t(ny) * tx_cnt + nx]);
          }
        }
        tdil_near[size_t(ty) * tx_cnt + tx] = mn;
      }
    }

    // Pass 3: 可変リングギャザー（合焦タイル早期スキップ）
    post::rows(ty_cnt, [&](int ty0) {
      for (int ty = ty0; ty < std::min(ty0 + 8, ty_cnt); ++ty) {
        const int y_beg = ty * 8;
        const int y_end = std::min(y_beg + 8, h);
        for (int tx = 0; tx < tx_cnt; ++tx) {
          const int x_beg = tx * 8;
          const int x_end = std::min(x_beg + 8, w);
          const size_t tid = size_t(ty) * tx_cnt + tx;
          const float t_far = tmax_far[tid];
          const float t_near = tdil_near[tid];
          if (t_far <= 0.5f && t_near <= 0.5f) {
            for (int y = y_beg; y < y_end; ++y)
              for (int x = x_beg; x < x_end; ++x) {
                Filtered out{};
                out.far = layers[y * w + x].far.color;
                filtered[y * w + x] = out;
              }
            continue;
          }
          for (int y = y_beg; y < y_end; ++y) {
            for (int x = x_beg; x < x_end; ++x) {
              const Pair &center = layers[y * w + x];
              Filtered out{};
              float far_weight = 0.f, near_weight = 0.f;
              auto lookup = [&](Tap t, float r) {
                const int xx = std::clamp(
                    int(std::floor(x + .5f + t.x * r * .5f)), 0, w - 1);
                const int yy = std::clamp(
                    int(std::floor(y + .5f + t.y * r * .5f)), 0, h - 1);
                return yy * w + xx;
              };
              auto pick_taps = [&](float coc) {
                if (coc <= 3.f)
                  return std::min(total_taps, 22);
                if (coc <= 8.f)
                  return std::min(total_taps, 43);
                return total_taps;
              };
              if (center.far.radius > .5f) {
                const float r_far = center.far.radius;
                const int n_taps = pick_taps(r_far);
                for (int i = 0; i < n_taps; ++i) {
                  const Tap t = kernel[i];
                  const Layer &l = layers[lookup(t, r_far)].far;
                  const float dist = std::hypot(t.x, t.y) * r_far;
                  const float weight =
                      l.coverage * std::clamp(l.radius - dist + 1.f, 0.f, 1.f);
                  add(out.far, l.color.data(), weight);
                  far_weight += weight;
                }
                normalize(out.far, far_weight);
              }
              if (far_weight <= 0.f)
                out.far = center.far.color;

              if (t_near > .5f) {
                const int n_taps = pick_taps(t_near);
                for (int i = 0; i < n_taps; ++i) {
                  const Tap t = kernel[i];
                  const Layer &l = layers[lookup(t, t_near)].near;
                  const float dist = std::hypot(t.x, t.y) * t_near;
                  const float weight =
                      l.coverage * std::clamp(l.radius - dist + 1.f, 0.f, 1.f);
                  add(out.near, l.color.data(), weight);
                  near_weight += weight;
                }
                normalize(out.near, near_weight);
                out.alpha = std::clamp(near_weight / float(n_taps), 0.f, 1.f);
              }
              filtered[y * w + x] = out;
            }
          }
        }
      }
    });

    // Pass 4: 3x3 テントフィルタ（半解像度のボケ粒状感を滑らかにする）
    post::rows(h, [&](int y0) {
      constexpr float kTent[3][3] = {
          {1.f / 16.f, 2.f / 16.f, 1.f / 16.f},
          {2.f / 16.f, 4.f / 16.f, 2.f / 16.f},
          {1.f / 16.f, 2.f / 16.f, 1.f / 16.f},
      };
      for (int y = y0; y < std::min(y0 + 8, h); ++y) {
        const int ty = y >> 3;
        for (int x = 0; x < w; ++x) {
          const int tx = x >> 3;
          const size_t tid = size_t(ty) * tx_cnt + tx;
          if (tmax_far[tid] <= 0.5f && tdil_near[tid] <= 0.5f) {
            smoothed[y * w + x] = filtered[y * w + x];
            continue;
          }
          Filtered out{};
          float fw = 0.f, nw = 0.f;
          for (int dy = -1; dy <= 1; ++dy) {
            const int yy = std::clamp(y + dy, 0, h - 1);
            for (int dx = -1; dx <= 1; ++dx) {
              const int xx = std::clamp(x + dx, 0, w - 1);
              const float tw = kTent[dy + 1][dx + 1];
              const Filtered &f = filtered[yy * w + xx];
              add(out.far, f.far.data(), tw);
              fw += tw;
              if (f.alpha > 0.f) {
                add(out.near, f.near.data(), tw * f.alpha);
                out.alpha += tw * f.alpha;
                nw += tw * f.alpha;
              }
            }
          }
          normalize(out.far, fw);
          normalize(out.near, nw);
          smoothed[y * w + x] = out;
        }
      }
    });

    // Pass 5: フル解像度へ合成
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
          float alpha = 0.f, far_weight = 0.f;
          for (int sy = 0; sy < 2; ++sy)
            for (int sx = 0; sx < 2; ++sx) {
              const int k = ys[sy] * w + xs[sx];
              const Filtered &b = smoothed[k];
              const float weight = (sx ? fx : 1.f - fx) * (sy ? fy : 1.f - fy);
              add(near, b.near.data(), weight * b.alpha);
              alpha += weight * b.alpha;
              const float wf = weight * layers[k].far.coverage;
              add(far, b.far.data(), wf);
              far_weight += wf;
            }
          float *dst = hdr + 3 * i;
          const float mix =
              far_weight > 0.f ? std::clamp(r - .5f, 0.f, 1.f) : 0.f;
          if (mix > 0.f)
            for (int c = 0; c < 3; ++c)
              dst[c] += mix * (far[c] / far_weight - dst[c]);
          if (alpha > 0.f)
            for (int c = 0; c < 3; ++c)
              dst[c] = dst[c] * (1.f - alpha) + near[c];
        }
    });
    return 0;
  } catch (const std::bad_alloc &) {
    return -1;
  }
}
