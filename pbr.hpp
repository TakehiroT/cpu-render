// glTF Metallic-Roughnessの単一散乱GGXと、環境光のSplit-Sum近似。
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace pbr {
using V = std::array<double, 3>;
constexpr double pi = 3.14159265358979323846;
inline double dot(V a, V b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline V unit(V v) {
  const double s = 1 / std::sqrt(std::max(1e-20, dot(v, v)));
  for (double &x : v)
    x *= s;
  return v;
}
struct Map {
  const float *sh;
  const float *const *mips;
  int width, levels;
  const float *lut;
  int lut_size;
  // v2: ボックス視差補正反射プローブ（has_box == 0 なら無限遠 IBL とビット完全一致）
  int has_box;
  float box_min[3];
  float box_max[3];
  float probe_pos[3];
  const Map *probes;
  int probe_count;
};

// 法線マップのミップ平均長（<=1）から Toksvig 粗さ加算を行い、鏡面エイリアシングを防ぐ。
inline double toksvig_roughness(double rough, double normal_len) {
  if (normal_len >= 0.9999)
    return rough;
  const double s = std::clamp(normal_len, 1e-4, 1.0);
  const double variance = (1.0 - s) / s;
  return std::clamp(std::sqrt(rough * rough + variance), 0.045, 1.0);
}
inline double bilinear(const float *data, int w, int h, int channels, int c,
                       double u, double v, bool repeat) {
  const double px = u * w - .5, py = std::clamp(v * h - .5, 0., double(h - 1));
  int x = int(std::floor(px)), y = int(py);
  const double fx = px - x, fy = py - y;
  auto column = [&](int i) {
    return repeat ? (i % w + w) % w : std::clamp(i, 0, w - 1);
  };
  auto row = [&](int j) {
    return (1 - fx) * data[(j * w + column(x)) * channels + c] +
           fx * data[(j * w + column(x + 1)) * channels + c];
  };
  return (1 - fy) * row(y) + fy * row(std::min(y + 1, h - 1));
}
struct Surface {
  V normal, view, base, f0;
  double metal, rough, nv, scale = 1., bias = 0.;
  Surface(V n, V v, V color, double m, double r, const Map *map)
      : normal(n), view(v), base(color), metal(m),
        rough(std::clamp(r, .045, 1.)), nv(std::max(1e-6, dot(n, v))) {
    if (map && map->lut) {
      scale = bilinear(map->lut, map->lut_size, map->lut_size, 2, 0, nv, rough,
                       false);
      bias = bilinear(map->lut, map->lut_size, map->lut_size, 2, 1, nv, rough,
                      false);
    }
    for (int k = 0; k < 3; ++k)
      f0[k] = .04 + (color[k] - .04) * metal;
  }
  void direct(V l, const float *color, double power, float *out) const {
    double nl = dot(normal, l);
    if (nl <= 0 || power <= 0)
      return;
    V h = unit({view[0] + l[0], view[1] + l[1], view[2] + l[2]});
    const double nh = std::clamp(dot(normal, h), 0., 1.),
                 vh = std::clamp(dot(view, h), 0., 1.);
    const double fc = std::pow(1 - vh, 5), a2 = rough * rough * rough * rough;
    const double den = nh * nh * (a2 - 1) + 1;
    const double d = a2 / (pi * den * den);
    const double vis =
        .5 / std::max(1e-10, nl * std::sqrt(nv * nv * (1 - a2) + a2) +
                                 nv * std::sqrt(nl * nl * (1 - a2) + a2));
    for (int k = 0; k < 3; ++k) {
      const double f = f0[k] + (1 - f0[k]) * fc;
      const double dielectric = .04 + .96 * fc;
      const double compensation =
          1 + f0[k] * (1 / std::max(.001, scale + bias) - 1);
      out[k] += float(nl * power * color[k] *
                      (base[k] * (1 - metal) * (1 - dielectric) / pi +
                       f * d * vis * compensation));
    }
  }
};
// 複数地点の拡散・鏡面を同じ重みで補間。プローブ自体ではその地点の値に一致する。
template <typename F>
inline void for_probes(const Map &m, const V &p, F sample) {
  if (!m.probes || m.probe_count < 2) { sample(m, 1.0); return; }
  double weights[16], sum = 0.;
  const int count = std::min(16, m.probe_count);
  for (int i = 0; i < count; ++i) {
    const Map &probe = m.probes[i];
    double dist2 = 0;
    for (int k = 0; k < 3; ++k) {
      const double d = p[k] - probe.probe_pos[k];
      dist2 += d * d;
    }
    if (dist2 < 1e-12) { sample(probe, 1.); return; }
    weights[i] = 1. / dist2;
    sum += weights[i];
  }
  for (int i = 0; i < count; ++i) sample(m.probes[i], weights[i] / sum);
}

inline void environmental(const Surface &s, const Map &m, double strength,
                          float *out, const V *world_pos = nullptr) {
  if (m.probes && m.probe_count > 1 && world_pos) {
    for_probes(m, *world_pos, [&](const Map &probe, double weight) {
      environmental(s, probe, strength * weight, out, world_pos);
    });
    return;
  }
  const auto [x, y, z] = s.normal;
  const double sh[9] = {.2820947918,
                        .4886025119 * y,
                        .4886025119 * z,
                        .4886025119 * x,
                        1.092548431 * x * y,
                        1.092548431 * y * z,
                        .3153915653 * (3 * z * z - 1),
                        1.092548431 * x * z,
                        .5462742153 * (x * x - y * y)};
  V r{};
  for (int k = 0; k < 3; ++k)
    r[k] = 2 * s.nv * s.normal[k] - s.view[k];
  if (m.has_box && world_pos &&
      (*world_pos)[0] >= m.box_min[0] && (*world_pos)[0] <= m.box_max[0] &&
      (*world_pos)[1] >= m.box_min[1] && (*world_pos)[1] <= m.box_max[1] &&
      (*world_pos)[2] >= m.box_min[2] && (*world_pos)[2] <= m.box_max[2]) {
    double t_min = std::numeric_limits<double>::infinity();
    for (int k = 0; k < 3; ++k) {
      if (std::abs(r[k]) > 1e-8) {
        const double t0 = (double(m.box_min[k]) - (*world_pos)[k]) / r[k];
        const double t1 = (double(m.box_max[k]) - (*world_pos)[k]) / r[k];
        const double t_far = std::max(t0, t1);
        if (t_far >= 0.0 && t_far < t_min)
          t_min = t_far;
      }
    }
    if (std::isfinite(t_min)) {
      V hit = {(*world_pos)[0] + r[0] * t_min, (*world_pos)[1] + r[1] * t_min,
               (*world_pos)[2] + r[2] * t_min};
      if (std::abs(hit[0]-m.probe_pos[0]) + std::abs(hit[1]-m.probe_pos[1]) +
          std::abs(hit[2]-m.probe_pos[2]) > 1e-10)
        r = unit({hit[0] - double(m.probe_pos[0]),
                hit[1] - double(m.probe_pos[1]),
                hit[2] - double(m.probe_pos[2])});
    }
  }
  const double norm = std::abs(r[0]) + std::abs(r[1]) + std::abs(r[2]);
  double u = r[0] / norm, v = r[2] / norm;
  if (r[1] < 0) {
    double old_u = u;
    u = std::copysign(1 - std::abs(v), u);
    v = std::copysign(1 - std::abs(old_u), v);
  }
  u = u * .5 + .5;
  v = v * .5 + .5;
  const double lod = s.rough * (m.levels - 1);
  const int lo = int(lod), hi = std::min(lo + 1, m.levels - 1);
  const double a = s.scale, b = s.bias;
  const double missing = std::clamp(1. - a - b, 0., 1.);
  auto multiple = [&](double f0) {
    const double average = f0 + (1 - f0) / 21.;
    return (f0 * a + b) * average * missing /
           std::max(1e-8, 1. - missing * average);
  };
  const double dielectric_multi = multiple(.04);
  for (int k = 0; k < 3; ++k) {
    double irradiance = 0;
    for (int i = 0; i < 9; ++i)
      irradiance += sh[i] * m.sh[i * 3 + k];
    auto spec = [&](int mip) {
      int w = m.width >> mip;
      return bilinear(m.mips[mip], w + 2, w + 2, 3, k, (u * w + 1) / (w + 2),
                      (v * w + 1) / (w + 2), false);
    };
    double radiance = spec(lo) * (1 - (lod - lo)) + spec(hi) * (lod - lo);
    const double metal_multi = multiple(s.base[k]) * s.metal;
    const double dielec_multi = dielectric_multi * (1 - s.metal);
    const double diffuse =
        s.base[k] * (1 - s.metal) * (1 - .04 * a - b - dielectric_multi);
    // 金属の多重散乱補償は低周波拡散ではなくスペキュラ環境放射輝度側へ掛けると古びた金箔の光沢が濁らない
    const double rough_env =
        0.5 * radiance + 0.5 * std::max(0., irradiance) / pi;
    out[k] +=
        float(strength * (std::max(0., irradiance) * (diffuse + dielec_multi) / pi +
                          radiance * (s.f0[k] * a + b) +
                          rough_env * metal_multi));
  }
}
} // namespace pbr

extern "C" int pbr_map_struct_size() { return int(sizeof(pbr::Map)); }
extern "C" float pbr_toksvig_roughness(float rough, float normal_len) {
  return float(pbr::toksvig_roughness(double(rough), double(normal_len)));
}
