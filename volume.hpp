// ワールド座標の有限な均質媒質と、軸から滑らかに暗くなる有限の光束。
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

using Vec3 = std::array<double, 3>;
struct Shaft {
  Vec3 start, axis, radiance;
  double length, radius, surface;
  Vec3 shadow_u, shadow_v; // 光束の始点からの変位を粗い格子の画素に変換
  int grid_size, layers, map_size;
  double first_blocker;
  const float *coverage, *depth;
};
struct Fog {
  Vec3 low, high, color, eye, ray_x, ray_y, ray_center;
  double density, depth_scale, depth_bias;
  int count;
  const Shaft *shafts;
  Vec3 clip_normal;
  double clip_distance; // 鏡像視点から反射面までの符号付き垂直距離。通常の視点は0。
};

static inline Vec3 minus3(const Vec3 &a, const Vec3 &b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
static inline double dot3(const Vec3 &a, const Vec3 &b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
static inline Vec3 advance(const Vec3 &p, const Vec3 &v, double distance) {
  return {p[0] + v[0] * distance, p[1] + v[1] * distance,
          p[2] + v[2] * distance};
}

struct Interval {
  double lo, hi;
};
static inline bool clip_slab(Interval &t, double origin, double slope,
                             double lo, double hi) {
  if (std::abs(slope) < 1e-14)
    return origin >= lo && origin <= hi;
  double a = (lo - origin) / slope, b = (hi - origin) / slope;
  if (a > b)
    std::swap(a, b);
  if (a > t.lo)
    t.lo = a;
  if (b < t.hi)
    t.hi = b;
  return t.hi > t.lo;
}

static inline bool clip_slab_rel(Interval &t, double slope, double dlo,
                                 double dhi) {
  if (std::abs(slope) < 1e-14)
    return dlo <= 0.0 && dhi >= 0.0;
  double a = dlo / slope, b = dhi / slope;
  if (a > b)
    std::swap(a, b);
  if (a > t.lo)
    t.lo = a;
  if (b < t.hi)
    t.hi = b;
  return t.hi > t.lo;
}

// 各格子点の値は「光源からその点までに遮られた面積率」。
static inline double mix_shadow(double a, double b, double t) {
  return a + (b - a) * t;
}
static inline double blocked_at(const Shaft &beam, double x, double y,
                                double z) {
  const int n = beam.grid_size;
  const int layers = beam.layers;
  if (x < 0.0)
    x = 0.0;
  else if (x > double(n - 1))
    x = double(n - 1);
  if (y < 0.0)
    y = 0.0;
  else if (y > double(n - 1))
    y = double(n - 1);
  if (z < 0.0)
    z = 0.0;
  else if (z > double(layers - 1))
    z = double(layers - 1);
  const int ix = std::min(int(x), n - 2);
  const int iy = std::min(int(y), n - 2);
  const int iz = std::min(int(z), layers - 2);
  const double fx = x - ix;
  const double fy = y - iy;
  const double fz = z - iz;
  const float *p0 = beam.coverage + (iz * n + iy) * n + ix;
  const float *p1 = p0 + n * n;
  const double a0 = mix_shadow(mix_shadow(p0[0], p0[1], fx),
                               mix_shadow(p0[n], p0[n + 1], fx), fy);
  const double a1 = mix_shadow(mix_shadow(p1[0], p1[1], fx),
                               mix_shadow(p1[n], p1[n + 1], fx), fy);
  return mix_shadow(a0, a1, fz);
}

// 1フレームに1回だけ計算する光束の定数データ（画面空間AABB + 2D遮蔽スパースマスク）
struct PreparedShaft {
  const Shaft *beam;
  Vec3 rel;
  Vec3 offset;
  double axial;
  double r2;
  double c0;
  double base_u;
  double base_v;
  double z_scale;
  int screen_xmin, screen_ymin, screen_xmax, screen_ymax;
  bool has_surface;
  // 2D 遮蔽スパース最適化（coverage最終層の2x2非ゼロ判定 + 遮蔽BB）
  bool has_any_occ;
  double occ_umin, occ_umax, occ_vmin, occ_vmax;
  std::vector<uint8_t> quad_nonzero; // (n-1) * n サイズ
};

struct PreparedFog {
  const Fog *fog;
  int count;
  bool any_surface;
  uint32_t surface_mask;
  double rel_low[3], rel_high[3];
  std::vector<PreparedShaft> shafts;

  void init(const Fog *f, const double *mvp, int dst_w, int dst_h) {
    fog = f;
    count = f ? f->count : 0;
    any_surface = false;
    surface_mask = 0;
    if (!f)
      return;
    for (int k = 0; k < 3; ++k) {
      rel_low[k] = f->low[k] - f->eye[k];
      rel_high[k] = f->high[k] - f->eye[k];
    }
    shafts.resize(count);
    for (int i = 0; i < count; ++i) {
      const Shaft &b = f->shafts[i];
      PreparedShaft &ps = shafts[i];
      ps.beam = &b;
      ps.rel = minus3(f->eye, b.start);
      ps.axial = dot3(ps.rel, b.axis);
      ps.offset = advance(ps.rel, b.axis, -ps.axial);
      ps.r2 = b.radius * b.radius;
      ps.c0 = dot3(ps.offset, ps.offset);
      ps.base_u = dot3(ps.rel, b.shadow_u) + b.grid_size * 0.5 - 0.5;
      ps.base_v = dot3(ps.rel, b.shadow_v) + b.grid_size * 0.5 - 0.5;
      ps.z_scale = (b.layers - 1) / b.length;
      ps.has_surface = (b.surface > 0.0);
      if (ps.has_surface) {
        any_surface = true;
        if (i < 32)
          surface_mask |= (1u << i);
      }

      // 遮蔽グリッドの2Dスパースマスク構築（最終層が0なら全層0！）
      ps.has_any_occ = false;
      ps.quad_nonzero.clear();
      if (b.coverage && b.grid_size >= 2 && b.layers >= 2) {
        const int n = b.grid_size;
        const float *last = b.coverage + (b.layers - 1) * n * n;
        ps.quad_nonzero.assign(size_t(n) * size_t(n), 0);
        int umin = n, umax = -1, vmin = n, vmax = -1;
        for (int iy = 0; iy < n - 1; ++iy) {
          const float *r0 = last + iy * n;
          const float *r1 = r0 + n;
          for (int ix = 0; ix < n - 1; ++ix) {
            if (r0[ix] > 0.f || r0[ix + 1] > 0.f || r1[ix] > 0.f ||
                r1[ix + 1] > 0.f) {
              ps.quad_nonzero[size_t(iy) * n + ix] = 1;
              if (ix < umin) umin = ix;
              if (ix > umax) umax = ix;
              if (iy < vmin) vmin = iy;
              if (iy > vmax) vmax = iy;
            }
          }
        }
        if (umax >= umin) {
          ps.has_any_occ = true;
          // クランプ境界（x<0 -> ix=0, x>n-1 -> ix=n-2）を考慮して端セルが非ゼロなら無限遠側へ拡張
          ps.occ_umin = (umin == 0) ? -1e18 : double(umin);
          ps.occ_umax = (umax == n - 2) ? 1e18 : double(umax + 1);
          ps.occ_vmin = (vmin == 0) ? -1e18 : double(vmin);
          ps.occ_vmax = (vmax == n - 2) ? 1e18 : double(vmax + 1);
        }
      }

      // 光束円柱 OBB の保守的スクリーン AABB
      ps.screen_xmin = 0;
      ps.screen_ymin = 0;
      ps.screen_xmax = dst_w - 1;
      ps.screen_ymax = dst_h - 1;
      if (mvp) {
        Vec3 up = (std::abs(b.axis[1]) > 0.99) ? Vec3{0, 0, 1} : Vec3{0, 1, 0};
        Vec3 u = {up[1] * b.axis[2] - up[2] * b.axis[1],
                  up[2] * b.axis[0] - up[0] * b.axis[2],
                  up[0] * b.axis[1] - up[1] * b.axis[0]};
        double ulen = std::sqrt(dot3(u, u));
        u[0] /= ulen;
        u[1] /= ulen;
        u[2] /= ulen;
        Vec3 v = {b.axis[1] * u[2] - b.axis[2] * u[1],
                  b.axis[2] * u[0] - b.axis[0] * u[2],
                  b.axis[0] * u[1] - b.axis[1] * u[0]};
        const double R = b.radius * 1.01 + 1e-4;
        const Vec3 end = advance(b.start, b.axis, b.length);
        double minx = 1e30, miny = 1e30, maxx = -1e30, maxy = -1e30;
        bool all_in_front = true;
        for (int e = 0; e < 2 && all_in_front; ++e) {
          const Vec3 &base = (e == 0) ? b.start : end;
          for (int su = -1; su <= 1; su += 2) {
            for (int sv = -1; sv <= 1; sv += 2) {
              double px = base[0] + su * R * u[0] + sv * R * v[0];
              double py = base[1] + su * R * u[1] + sv * R * v[1];
              double pz = base[2] + su * R * u[2] + sv * R * v[2];
              double cw = mvp[12] * px + mvp[13] * py + mvp[14] * pz + mvp[15];
              if (cw <= 1e-4) {
                all_in_front = false;
                break;
              }
              double cx =
                  (mvp[0] * px + mvp[1] * py + mvp[2] * pz + mvp[3]) / cw;
              double cy =
                  (mvp[4] * px + mvp[5] * py + mvp[6] * pz + mvp[7]) / cw;
              double sx = (1.0 + cx) * dst_w * 0.5;
              double sy = (1.0 - cy) * dst_h * 0.5;
              if (sx < minx) minx = sx;
              if (sx > maxx) maxx = sx;
              if (sy < miny) miny = sy;
              if (sy > maxy) maxy = sy;
            }
          }
        }
        if (all_in_front) {
          ps.screen_xmin = std::max(0, int(std::floor(minx)) - 2);
          ps.screen_ymin = std::max(0, int(std::floor(miny)) - 2);
          ps.screen_xmax = std::min(dst_w - 1, int(std::ceil(maxx)) + 2);
          ps.screen_ymax = std::min(dst_h - 1, int(std::ceil(maxy)) + 2);
        }
      }
    }
  }

  uint32_t tile_mask(int tx0, int ty0, int tx1, int ty1) const {
    if (!fog || count == 0)
      return 0;
    if (count > 32)
      return 0xFFFFFFFFu;
    uint32_t mask = 0;
    for (int i = 0; i < count; ++i) {
      const PreparedShaft &ps = shafts[i];
      if (ps.screen_xmax >= tx0 && ps.screen_xmin < tx1 &&
          ps.screen_ymax >= ty0 && ps.screen_ymin < ty1) {
        mask |= (1u << i);
      }
    }
    return mask;
  }
};

// 散乱積分のうち遮られる光量（スパーススキップ付き・100%ビット完全一致）
static inline double blocked_scatter_prep(const PreparedShaft &ps,
                                          const Fog &fog, Interval t,
                                          const Vec3 &ray, const Vec3 &slope,
                                          double speed, double entry) {
  const Shaft &beam = *ps.beam;
  if (!beam.coverage || !ps.has_any_occ ||
      !clip_slab(t, ps.axial, speed, beam.first_blocker, beam.length))
    return 0.0;
  const double dx = dot3(ray, beam.shadow_u);
  const double dy = dot3(ray, beam.shadow_v);
  // 視線区間 t が遮蔽物の存在する 2D UV ボックスと全く交わらなければ即 0！
  {
    Interval occ_t = t;
    if (!clip_slab(occ_t, ps.base_u, dx, ps.occ_umin, ps.occ_umax) ||
        !clip_slab(occ_t, ps.base_v, dy, ps.occ_vmin, ps.occ_vmax))
      return 0.0;
  }
  const int n = beam.grid_size;
  const double dz = speed * ps.z_scale;
  const double rate =
      std::max({std::abs(dx), std::abs(dy), std::abs(dz), fog.density});
  const int steps = std::max(1, int(std::ceil((t.hi - t.lo) * rate)));
  const double dt = (t.hi - t.lo) / steps;
  double mid = t.lo + dt * 0.5;
  double x = ps.base_u + mid * dx;
  double y = ps.base_v + mid * dy;
  double z = (ps.axial + mid * speed) * ps.z_scale;
  const double dtx = dt * dx, dty = dt * dy, dtz = dt * dz;
  double weight =
      -std::expm1(-fog.density * dt) * std::exp(-fog.density * (t.lo - entry));
  const double decay = std::exp(-fog.density * dt);
  const uint8_t *qnz = ps.quad_nonzero.data();
  const double n_max = double(n - 1);
  const int n_lim = n - 2;
  double sum = 0.0;
  for (int i = 0; i < steps; ++i) {
    const double cx = (x < 0.0) ? 0.0 : (x > n_max ? n_max : x);
    const double cy = (y < 0.0) ? 0.0 : (y > n_max ? n_max : y);
    const int ix = std::min(int(cx), n_lim);
    const int iy = std::min(int(cy), n_lim);
    if (qnz[iy * n + ix]) {
      const Vec3 radial = advance(ps.offset, slope, mid);
      const double profile = std::max(0.0, 1.0 - dot3(radial, radial) / ps.r2);
      if (profile > 0.0) {
        const double b = blocked_at(beam, x, y, z);
        if (b > 0.0)
          sum += weight * profile * profile * b;
      }
    }
    mid += dt;
    x += dtx;
    y += dty;
    z += dtz;
    weight *= decay;
  }
  return sum;
}

static inline double shaft_surface_visibility(const Shaft &beam,
                                              const Vec3 &rel, double along,
                                              double cosine) {
  if (!beam.depth || along <= beam.first_blocker)
    return 1.0;
  const int n = beam.map_size;
  const double ratio = double(n) / beam.grid_size;
  double x = std::clamp(dot3(rel, beam.shadow_u) * ratio + n * .5 - .5, 0.,
                        double(n - 1));
  double y = std::clamp(dot3(rel, beam.shadow_v) * ratio + n * .5 - .5, 0.,
                        double(n - 1));
  const int ix = std::min(int(x), n - 2);
  const int iy = std::min(int(y), n - 2);
  const double bias = 2 * beam.radius / n / std::max(0.1, cosine);
  const double z = 2 * (along - bias) / beam.length - 1;
  const float *p = beam.depth + iy * n + ix;
  return mix_shadow(mix_shadow(z <= p[0], z <= p[1], x - ix),
                    mix_shadow(z <= p[n], z <= p[n + 1], x - ix), y - iy);
}

static inline double scatter_prep(const PreparedShaft &ps, const Fog &fog,
                                  const Vec3 &ray, Interval medium) {
  const Shaft &beam = *ps.beam;
  const double speed = dot3(ray, beam.axis);
  Interval t = medium;
  if (!clip_slab(t, ps.axial, speed, 0.0, beam.length))
    return 0.0;
  const Vec3 slope = advance(ray, beam.axis, -speed);
  const double a = dot3(slope, slope);
  if (a > 1e-24) {
    const double center = -dot3(ps.offset, slope) / a;
    const Vec3 nearest = advance(ps.offset, slope, center);
    const double span2 = (ps.r2 - dot3(nearest, nearest)) / a;
    if (span2 <= 0.0)
      return 0.0;
    const double span = std::sqrt(span2);
    t.lo = std::max(t.lo, center - span);
    t.hi = std::min(t.hi, center + span);
  } else if (ps.c0 >= ps.r2) {
    return 0.0;
  }

  t.hi = std::min(t.hi, medium.lo + 32.0 / fog.density);
  if (t.hi <= t.lo)
    return 0.0;
  const int pieces =
      std::max(1, int(std::ceil((t.hi - t.lo) * fog.density / 2.0)));
  const double half = (t.hi - t.lo) / (2 * pieces);
  double total = 0.0;
  const double nodes[] = {-0.7745966692414834, 0.0, 0.7745966692414834};
  const double weights[] = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};
  for (int j = 0; j < pieces; ++j) {
    const double mid = t.lo + (2 * j + 1) * half;
    for (int k = 0; k < 3; ++k) {
      const double x = mid + nodes[k] * half;
      const Vec3 radial = advance(ps.offset, slope, x);
      const double profile =
          std::max(0.0, 1.0 - dot3(radial, radial) / ps.r2);
      total += weights[k] * profile * profile *
               std::exp(-fog.density * (x - medium.lo));
    }
  }
  const double incident = total * half * fog.density;
  if (!beam.coverage || !ps.has_any_occ)
    return incident;
  return std::max(0.0,
                  incident - blocked_scatter_prep(ps, fog, t, ray, slope, speed,
                                                  medium.lo));
}

static inline double scatter(const Shaft &beam, const Fog &fog, const Vec3 &ray,
                             Interval medium) {
  PreparedFog pf;
  Fog one = fog;
  one.count = 1;
  one.shafts = &beam;
  pf.init(&one, nullptr, 1, 1);
  return scatter_prep(pf.shafts[0], fog, ray, medium);
}

static inline Vec3 view_ray(const Fog &fog, int x, int y, int width,
                            int height) {
  const double nx = 2.0 * (x + .5) / width - 1.0;
  const double ny = 1.0 - 2.0 * (y + .5) / height;
  return advance(advance(fog.ray_center, fog.ray_x, nx), fog.ray_y, ny);
}
static inline double inverse_distance(const Fog &fog, double depth) {
  return fog.depth_scale * depth + fog.depth_bias;
}

static inline bool clip_mirror_medium(const Fog &fog, const Vec3 &ray, Interval &medium) {
  if (fog.clip_distance <= 0)
    return true;
  const double slope = dot3(fog.clip_normal, ray);
  if (slope <= 0)
    return false;
  medium.lo = std::max(medium.lo, fog.clip_distance / slope);
  return medium.hi > medium.lo;
}

static inline void fog_color_prep(const PreparedFog &pf, Vec3 ray, double depth,
                                  uint32_t active_mask, float *rgb) {
  const Fog &fog = *pf.fog;
  const double norm = std::sqrt(dot3(ray, ray));
  Interval medium{0.0, norm / inverse_distance(fog, depth)};
  ray[0] /= norm;
  ray[1] /= norm;
  ray[2] /= norm;
  if (!clip_mirror_medium(fog, ray, medium))
    return;
  if (!clip_slab_rel(medium, ray[0], pf.rel_low[0], pf.rel_high[0]) ||
      !clip_slab_rel(medium, ray[1], pf.rel_low[1], pf.rel_high[1]) ||
      !clip_slab_rel(medium, ray[2], pf.rel_low[2], pf.rel_high[2]))
    return;
  const double opacity = -std::expm1(-fog.density * (medium.hi - medium.lo));
  for (int k = 0; k < 3; ++k)
    rgb[k] += float((fog.color[k] - rgb[k]) * opacity);
  if (active_mask == 0)
    return;
  if (pf.count <= 32) {
    uint32_t m = active_mask;
    while (m) {
      int i = __builtin_ctz(m);
      m &= m - 1;
      const double amount = scatter_prep(pf.shafts[i], fog, ray, medium);
      if (amount > 0.0) {
        const auto &rad = pf.shafts[i].beam->radiance;
        rgb[0] += float(amount * rad[0]);
        rgb[1] += float(amount * rad[1]);
        rgb[2] += float(amount * rad[2]);
      }
    }
  } else {
    for (int i = 0; i < pf.count; ++i) {
      const double amount = scatter_prep(pf.shafts[i], fog, ray, medium);
      if (amount > 0.0) {
        const auto &rad = fog.shafts[i].radiance;
        rgb[0] += float(amount * rad[0]);
        rgb[1] += float(amount * rad[1]);
        rgb[2] += float(amount * rad[2]);
      }
    }
  }
}

static inline void fog_color(const Fog &fog, Vec3 ray, double depth,
                             float *rgb) {
  const double norm = std::sqrt(dot3(ray, ray));
  Interval medium{0.0, norm / inverse_distance(fog, depth)};
  ray[0] /= norm;
  ray[1] /= norm;
  ray[2] /= norm;
  if (!clip_mirror_medium(fog, ray, medium))
    return;
  for (int k = 0; k < 3; ++k)
    if (!clip_slab(medium, fog.eye[k], ray[k], fog.low[k], fog.high[k]))
      return;
  const double opacity = -std::expm1(-fog.density * (medium.hi - medium.lo));
  for (int k = 0; k < 3; ++k)
    rgb[k] += float((fog.color[k] - rgb[k]) * opacity);
  for (int i = 0; i < fog.count; ++i) {
    const auto &beam = fog.shafts[i];
    const double amount = scatter(beam, fog, ray, medium);
    if (amount > 0.0) {
      rgb[0] += float(amount * beam.radiance[0]);
      rgb[1] += float(amount * beam.radiance[1]);
      rgb[2] += float(amount * beam.radiance[2]);
    }
  }
}

static inline bool fog_has_surface_shafts(const Fog &fog) {
  for (int i = 0; i < fog.count; ++i)
    if (fog.shafts[i].surface > 0.0)
      return true;
  return false;
}

static inline Vec3 shaft_lighting_masked(const Fog &fog, const Vec3 &point,
                                         const Vec3 &normal,
                                         uint32_t active_mask) {
  Vec3 light{0.0, 0.0, 0.0};
  if (active_mask == 0)
    return light;
  if (point[0] < fog.low[0] || point[0] > fog.high[0] ||
      point[1] < fog.low[1] || point[1] > fog.high[1] ||
      point[2] < fog.low[2] || point[2] > fog.high[2])
    return light;
  if (fog.count <= 32) {
    uint32_t m = active_mask;
    while (m) {
      int i = __builtin_ctz(m);
      m &= m - 1;
      const auto &beam = fog.shafts[i];
      if (beam.surface <= 0.0)
        continue;
      const double cos_n = -dot3(normal, beam.axis);
      if (cos_n <= 0.0)
        continue;
      const Vec3 rel = minus3(point, beam.start);
      const double along = dot3(rel, beam.axis);
      if (along < 0.0 || along > beam.length)
        continue;
      const Vec3 radial = advance(rel, beam.axis, -along);
      const double p = 1.0 - dot3(radial, radial) / (beam.radius * beam.radius);
      if (p <= 0.0)
        continue;
      double scale = beam.surface * p * p * cos_n;
      scale *= shaft_surface_visibility(beam, rel, along, cos_n);
      light[0] += scale * beam.radiance[0];
      light[1] += scale * beam.radiance[1];
      light[2] += scale * beam.radiance[2];
    }
  } else {
    for (int i = 0; i < fog.count; ++i) {
      const auto &beam = fog.shafts[i];
      if (beam.surface <= 0.0)
        continue;
      const double cos_n = -dot3(normal, beam.axis);
      if (cos_n <= 0.0)
        continue;
      const Vec3 rel = minus3(point, beam.start);
      const double along = dot3(rel, beam.axis);
      if (along < 0.0 || along > beam.length)
        continue;
      const Vec3 radial = advance(rel, beam.axis, -along);
      const double p = 1.0 - dot3(radial, radial) / (beam.radius * beam.radius);
      if (p <= 0.0)
        continue;
      double scale = beam.surface * p * p * cos_n;
      scale *= shaft_surface_visibility(beam, rel, along, cos_n);
      light[0] += scale * beam.radiance[0];
      light[1] += scale * beam.radiance[1];
      light[2] += scale * beam.radiance[2];
    }
  }
  return light;
}

static inline Vec3 shaft_lighting(const Fog &fog, const Vec3 &point,
                                  const Vec3 &normal) {
  return shaft_lighting_masked(fog, point, normal, 0xFFFFFFFFu);
}
