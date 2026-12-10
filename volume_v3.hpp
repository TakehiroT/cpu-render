#pragma once
// Native C++17 volumetric moving-head light cones (Fresnel edge fade) and
// multi-layer 3D curl-noise smoke (TexNoise + LayerWeight + BLENDED additive).
// Evaluated in linear HDR with depth-buffer occlusion before DOF / bloom / tonemap.

#include "parallel.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>

struct VolumeCone {
  float origin[3];
  float dir[3]; // unit axis from origin toward target
  float color[3];
  float length;
  float tan_half;      // tan(half_angle_rad)
  float intensity;
  float edge_softness; // Fresnel / radial edge exponent (>= 0.5)
  float axial_decay;   // attenuation along cone axis (>= 0)
  int32_t steps;       // raymarch samples inside cone (default 16)
};

struct CurlSmoke {
  float box_min[3];
  float box_max[3];
  float color[3];
  float rim_color[3];
  float density;
  float scale;        // spatial frequency of 3D noise
  float speed;        // drift speed along +Y / curl advection
  float time;         // seconds (frame / fps)
  float layer_weight; // Fresnel-like edge rim emphasis [0..2]
  int32_t octaves;    // 1..3
  int32_t steps;      // raymarch steps (default 18)
  uint32_t seed;
};

namespace vol3 {

inline float hash3(int ix, int iy, int iz, uint32_t seed) {
  uint32_t h = static_cast<uint32_t>(ix) * 374761393u ^
               static_cast<uint32_t>(iy) * 668265263u ^
               static_cast<uint32_t>(iz) * 2147483647u ^ (seed * 1597334677u);
  h = (h ^ (h >> 13)) * 1274126177u;
  h ^= h >> 16;
  return static_cast<float>(h & 0x00FFFFFFu) * (1.f / 16777216.f);
}

inline float smooth3(float t) { return t * t * (3.f - 2.f * t); }

inline float vnoise3(float x, float y, float z, uint32_t seed) {
  int ix = static_cast<int>(std::floor(x));
  int iy = static_cast<int>(std::floor(y));
  int iz = static_cast<int>(std::floor(z));
  float fx = smooth3(x - static_cast<float>(ix));
  float fy = smooth3(y - static_cast<float>(iy));
  float fz = smooth3(z - static_cast<float>(iz));
  auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };
  float c000 = hash3(ix, iy, iz, seed);
  float c100 = hash3(ix + 1, iy, iz, seed);
  float c010 = hash3(ix, iy + 1, iz, seed);
  float c110 = hash3(ix + 1, iy + 1, iz, seed);
  float c001 = hash3(ix, iy, iz + 1, seed);
  float c101 = hash3(ix + 1, iy, iz + 1, seed);
  float c011 = hash3(ix, iy + 1, iz + 1, seed);
  float c111 = hash3(ix + 1, iy + 1, iz + 1, seed);
  float x00 = lerp(c000, c100, fx);
  float x10 = lerp(c010, c110, fx);
  float x01 = lerp(c001, c101, fx);
  float x11 = lerp(c011, c111, fx);
  return lerp(lerp(x00, x10, fy), lerp(x01, x11, fy), fz);
}

inline void curl_offset(float x, float y, float z, uint32_t seed, float out[3]) {
  constexpr float e = 0.08f;
  // 3 independent scalar potentials -> divergence-free curl displacement
  float dPz_dy = (vnoise3(x, y + e, z, seed + 17u) - vnoise3(x, y - e, z, seed + 17u)) / (2.f * e);
  float dPy_dz = (vnoise3(x, y, z + e, seed + 31u) - vnoise3(x, y, z - e, seed + 31u)) / (2.f * e);
  float dPx_dz = (vnoise3(x, y, z + e, seed + 53u) - vnoise3(x, y, z - e, seed + 53u)) / (2.f * e);
  float dPz_dx = (vnoise3(x + e, y, z, seed + 17u) - vnoise3(x - e, y, z, seed + 17u)) / (2.f * e);
  float dPy_dx = (vnoise3(x + e, y, z, seed + 31u) - vnoise3(x - e, y, z, seed + 31u)) / (2.f * e);
  float dPx_dy = (vnoise3(x, y + e, z, seed + 53u) - vnoise3(x, y - e, z, seed + 53u)) / (2.f * e);
  out[0] = dPz_dy - dPy_dz;
  out[1] = dPx_dz - dPz_dx;
  out[2] = dPy_dx - dPx_dy;
}

inline bool intersect_aabb(const float ro[3], const float rd[3],
                           const float bmin[3], const float bmax[3],
                           float &t_lo, float &t_hi) {
  t_lo = 0.f;
  t_hi = 1e9f;
  for (int k = 0; k < 3; ++k) {
    if (std::fabs(rd[k]) < 1e-8f) {
      if (ro[k] < bmin[k] || ro[k] > bmax[k]) return false;
    } else {
      float inv = 1.f / rd[k];
      float t0 = (bmin[k] - ro[k]) * inv;
      float t1 = (bmax[k] - ro[k]) * inv;
      if (t0 > t1) std::swap(t0, t1);
      t_lo = std::max(t_lo, t0);
      t_hi = std::min(t_hi, t1);
      if (t_hi <= t_lo) return false;
    }
  }
  return t_hi > t_lo;
}

inline void unproject(const double inv_mvp[16], double ndc_x, double ndc_y,
                      double ndc_z, double out[3]) {
  double x = inv_mvp[0] * ndc_x + inv_mvp[1] * ndc_y + inv_mvp[2] * ndc_z + inv_mvp[3];
  double y = inv_mvp[4] * ndc_x + inv_mvp[5] * ndc_y + inv_mvp[6] * ndc_z + inv_mvp[7];
  double z = inv_mvp[8] * ndc_x + inv_mvp[9] * ndc_y + inv_mvp[10] * ndc_z + inv_mvp[11];
  double w = inv_mvp[12] * ndc_x + inv_mvp[13] * ndc_y + inv_mvp[14] * ndc_z + inv_mvp[15];
  double iw = (std::fabs(w) > 1e-12) ? (1.0 / w) : 1.0;
  out[0] = x * iw;
  out[1] = y * iw;
  out[2] = z * iw;
}

inline void eval_cone(const VolumeCone &c, const float ro[3], const float rd[3],
                      float max_t, float acc[3]) {
  if (c.intensity <= 0.f || c.length <= 1e-4f || c.tan_half <= 1e-4f) return;
  // Bounding sphere around cone for fast early-out
  float max_r = c.length * c.tan_half;
  float mid[3] = {
      c.origin[0] + c.dir[0] * (c.length * 0.5f),
      c.origin[1] + c.dir[1] * (c.length * 0.5f),
      c.origin[2] + c.dir[2] * (c.length * 0.5f),
  };
  float bound_r = std::sqrt((c.length * 0.5f) * (c.length * 0.5f) + max_r * max_r);
  float oc[3] = {ro[0] - mid[0], ro[1] - mid[1], ro[2] - mid[2]};
  float b = oc[0] * rd[0] + oc[1] * rd[1] + oc[2] * rd[2];
  float c_sph = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - bound_r * bound_r;
  float disc = b * b - c_sph;
  if (disc <= 0.f) return;
  float sdisc = std::sqrt(disc);
  float t0 = std::max(0.f, -b - sdisc);
  float t1 = std::min(max_t, -b + sdisc);
  if (t1 <= t0) return;

  int steps = std::clamp(int(c.steps > 0 ? c.steps : 16), 4, 64);
  float dt = (t1 - t0) / static_cast<float>(steps);
  float soft = std::max(0.5f, c.edge_softness);
  float decay = std::max(0.f, c.axial_decay);
  float contrib = 0.f;

  for (int i = 0; i < steps; ++i) {
    float t = t0 + (static_cast<float>(i) + 0.5f) * dt;
    float vx = ro[0] + rd[0] * t - c.origin[0];
    float vy = ro[1] + rd[1] * t - c.origin[1];
    float vz = ro[2] + rd[2] * t - c.origin[2];
    float z = vx * c.dir[0] + vy * c.dir[1] + vz * c.dir[2];
    if (z <= 0.01f || z >= c.length) continue;
    float r_cone = z * c.tan_half;
    float px = vx - z * c.dir[0];
    float py = vy - z * c.dir[1];
    float pz = vz - z * c.dir[2];
    float r2 = px * px + py * py + pz * pz;
    float rc2 = r_cone * r_cone;
    if (r2 >= rc2) continue;
    float r_norm = std::sqrt(r2 / std::max(1e-8f, rc2));
    float fresnel_edge = std::pow(std::max(0.f, 1.f - r_norm * r_norm), soft);
    float z_norm = z / c.length;
    float axial = std::exp(-decay * z_norm) * (1.f - z_norm * z_norm);
    contrib += fresnel_edge * axial * dt;
  }
  float scale = contrib * c.intensity / std::max(0.5f, c.length * 0.5f);
  acc[0] += c.color[0] * scale;
  acc[1] += c.color[1] * scale;
  acc[2] += c.color[2] * scale;
}

inline void eval_curl_smoke(const CurlSmoke &s, const float ro[3],
                            const float rd[3], float max_t, float acc[3]) {
  if (s.density <= 0.f) return;
  float t0 = 0.f, t1 = 0.f;
  if (!intersect_aabb(ro, rd, s.box_min, s.box_max, t0, t1)) return;
  t1 = std::min(t1, max_t);
  if (t1 <= t0) return;

  int steps = std::clamp(int(s.steps > 0 ? s.steps : 16), 4, 48);
  int octs = std::clamp(int(s.octaves > 0 ? s.octaves : 2), 1, 3);
  float dt = (t1 - t0) / static_cast<float>(steps);
  float inv_ext[3] = {
      2.f / std::max(1e-4f, s.box_max[0] - s.box_min[0]),
      2.f / std::max(1e-4f, s.box_max[1] - s.box_min[1]),
      2.f / std::max(1e-4f, s.box_max[2] - s.box_min[2]),
  };
  float mid[3] = {
      0.5f * (s.box_min[0] + s.box_max[0]),
      0.5f * (s.box_min[1] + s.box_max[1]),
      0.5f * (s.box_min[2] + s.box_max[2]),
  };
  float drift = s.time * s.speed;
  float sum_base = 0.f;
  float sum_rim = 0.f;

  for (int i = 0; i < steps; ++i) {
    float t = t0 + (static_cast<float>(i) + 0.5f) * dt;
    float wx = ro[0] + rd[0] * t;
    float wy = ro[1] + rd[1] * t;
    float wz = ro[2] + rd[2] * t;
    // Soft box envelope to avoid hard cube walls
    float ex = 1.f - std::fabs(wx - mid[0]) * inv_ext[0];
    float ey = 1.f - std::fabs(wy - mid[1]) * inv_ext[1];
    float ez = 1.f - std::fabs(wz - mid[2]) * inv_ext[2];
    float env = std::clamp(ex * 2.5f, 0.f, 1.f) *
                std::clamp(ey * 2.5f, 0.f, 1.f) *
                std::clamp(ez * 2.5f, 0.f, 1.f);
    if (env <= 1e-4f) continue;

    float sx = wx * s.scale;
    float sy = wy * s.scale - drift;
    float sz = wz * s.scale;
    float curl[3];
    curl_offset(sx * 0.55f, sy * 0.55f, sz * 0.55f, s.seed, curl);
    float wx_n = sx + curl[0] * 0.45f;
    float wy_n = sy + curl[1] * 0.45f;
    float wz_n = sz + curl[2] * 0.45f;

    float fbm = 0.f;
    float amp = 0.55f;
    float freq = 1.f;
    for (int o = 0; o < octs; ++o) {
      fbm += amp * vnoise3(wx_n * freq, wy_n * freq, wz_n * freq,
                           s.seed + static_cast<uint32_t>(o) * 97u);
      freq *= 2.03f;
      amp *= 0.5f;
    }
    float wisp = std::max(0.f, fbm - 0.32f) * 1.65f * env;
    if (wisp <= 1e-4f) continue;
    // LayerWeight-like wispy silhouette rim emphasis
    float rim = std::pow(std::clamp(1.f - wisp, 0.f, 1.f), 1.5f) * wisp * s.layer_weight;
    sum_base += wisp * dt;
    sum_rim += rim * dt;
  }

  float d = s.density;
  acc[0] += (s.color[0] * sum_base + s.rim_color[0] * sum_rim) * d;
  acc[1] += (s.color[1] * sum_base + s.rim_color[1] * sum_rim) * d;
  acc[2] += (s.color[2] * sum_base + s.rim_color[2] * sum_rim) * d;
}

} // namespace vol3

extern "C" int post_volume_v3(float *hdr, const float *depth, int w, int h,
                              const double *inv_mvp, const double *eye,
                              const VolumeCone *cones, int num_cones,
                              const CurlSmoke *smokes, int num_smokes) {
  if (!hdr || !inv_mvp || !eye || w <= 0 || h <= 0) return -1;
  if (num_cones <= 0 && num_smokes <= 0) return 0;

  const float ro[3] = {static_cast<float>(eye[0]), static_cast<float>(eye[1]),
                       static_cast<float>(eye[2])};

  auto render_row = [&](int y) {
    const double ndc_y = 1.0 - 2.0 * (static_cast<double>(y) + 0.5) / static_cast<double>(h);
    float *row = hdr + size_t(y) * size_t(w) * 3;
    const float *drow = depth ? (depth + size_t(y) * size_t(w)) : nullptr;
    for (int x = 0; x < w; ++x) {
      const double ndc_x = 2.0 * (static_cast<double>(x) + 0.5) / static_cast<double>(w) - 1.0;
      double far_pt[3];
      const double z_ndc = (drow && drow[x] < 0.999999f) ? static_cast<double>(drow[x]) : 1.0;
      vol3::unproject(inv_mvp, ndc_x, ndc_y, z_ndc, far_pt);
      double dx = far_pt[0] - eye[0];
      double dy = far_pt[1] - eye[1];
      double dz = far_pt[2] - eye[2];
      double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
      if (dist < 1e-6) continue;
      float rd[3] = {static_cast<float>(dx / dist), static_cast<float>(dy / dist),
                     static_cast<float>(dz / dist)};
      float max_t = static_cast<float>(dist);
      float acc[3] = {0.f, 0.f, 0.f};
      for (int c = 0; c < num_cones; ++c)
        vol3::eval_cone(cones[c], ro, rd, max_t, acc);
      for (int s = 0; s < num_smokes; ++s)
        vol3::eval_curl_smoke(smokes[s], ro, rd, max_t, acc);
      row[3 * x + 0] += acc[0];
      row[3 * x + 1] += acc[1];
      row[3 * x + 2] += acc[2];
    }
  };

#ifdef __APPLE__
  struct Ctx { decltype(render_row) *fn; } ctx{&render_row};
  raster_apply(static_cast<size_t>(h), &ctx, [](void *p, size_t idx) {
    (*static_cast<Ctx *>(p)->fn)(static_cast<int>(idx));
  });
#else
  for (int y = 0; y < h; ++y) render_row(y);
#endif
  return 0;
}
