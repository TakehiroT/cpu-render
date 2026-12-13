// 追加ライト（point / spot / tube）のタイルカリングと画素評価、スポット影の参照。
// 減衰は KHR_lights_punctual に従う。ライトは呼び出し側が id 順に並べて渡し、
// 画素ではその順に加算する。
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

static constexpr int kMaxLights = 64;
static constexpr int kMaxShadowSpots = 2;

// Python（lighting.py の LightDesc）と同じ並び。
struct LightDesc {
  int32_t type; // 0: point、1: spot、2: tube、3: area（矩形）
  int32_t shadow_size;
  float color[3]; // 色 × 強度（線形）
  float reserved;
  double pos[3]; // point / spot / area の中心、tube の始点
  double end[3]; // tube の終点
  double dir[3]; // spot / area の光が進む向き（単位ベクトル）
  double range;  // 0 以下は無限
  double radius; // tube の管半径
  double cos_inner, cos_outer;
  double shadow_mvp[16]; // ワールド → 光源クリップ（行優先）
  double shadow_near, shadow_far, shadow_tan;
  const float *shadow;
  // v2: 矩形 area ライト（type == 3）
  double right[3];
  double up[3];
  double width;
  double height;
};

struct PreparedLight {
  int type;
  bool has_range;
  double pos[3], axis[3], uax[3], dir[3];
  double right[3], up[3];
  double half_w, half_h, area_radius;
  double range, range2, inv_range2;
  double radius2, len, len2;
  double angle_scale, angle_offset, cos_outer, sin_outer;
  float color[3];
  const float *shadow;
  int shadow_size;
  double shadow_mvp[16];
  double depth_scale; // 視線距離の差を NDC 深度の差へ直す係数（÷ 距離²）
  double texel;       // 距離 1 での影テクセルの一辺
};

// 点光源と面が重なったときに 1/d² が発散しないよう、距離は 1cm で下げ止める。
static constexpr double kMinLightDistance2 = 1e-4;

static inline bool invert4(const double *m, double *out) {
  double inv[16];
  inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] +
           m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
  inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] -
           m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
  inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] +
           m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
  inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] -
            m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
  inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] -
           m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
  inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] +
           m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
  inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] -
           m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
  inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] +
            m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
  inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] +
           m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
  inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] -
           m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
  inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] +
            m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
  inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] -
            m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
  inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] -
           m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
  inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] +
           m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
  inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] -
            m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
  inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] +
            m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];
  const double det =
      m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
  if (det == 0.0 || !std::isfinite(det))
    return false;
  const double inv_det = 1.0 / det;
  for (int i = 0; i < 16; ++i) {
    out[i] = inv[i] * inv_det;
    if (!std::isfinite(out[i]))
      return false;
  }
  return true;
}

struct PreparedLights {
  int count = 0;
  double inv[16];
  double step_x, step_y;
  PreparedLight l[kMaxLights];

  // 入力が不正なら false。0 灯なら count は 0 のままで、既存の経路をそのまま通る。
  bool init(const LightDesc *lights, int n, const double *mvp, int width,
            int height) {
    count = 0;
    if (n == 0)
      return true;
    if (n < 0 || n > kMaxLights || !lights || !invert4(mvp, inv))
      return false;
    step_x = 2.0 / width;
    step_y = 2.0 / height;
    int shadows = 0;
    for (int i = 0; i < n; ++i) {
      const LightDesc &s = lights[i];
      PreparedLight &d = l[i];
      if (s.type < 0 || s.type > 3)
        return false;
      d.type = s.type;
      for (int k = 0; k < 3; ++k) {
        if (!std::isfinite(s.color[k]) || s.color[k] < 0.f ||
            !std::isfinite(s.pos[k]))
          return false;
        d.color[k] = s.color[k];
        d.pos[k] = s.pos[k];
        d.axis[k] = d.dir[k] = d.right[k] = d.up[k] = 0.0;
      }
      d.half_w = d.half_h = d.area_radius = 0.0;
      if (!std::isfinite(s.range))
        return false;
      d.has_range = s.range > 0.0;
      d.range = d.has_range ? s.range : 0.0;
      d.range2 = d.range * d.range;
      d.inv_range2 = d.has_range ? 1.0 / d.range2 : 0.0;
      d.radius2 = d.len = d.len2 = 0.0;
      d.angle_scale = d.angle_offset = d.cos_outer = d.sin_outer = 0.0;
      d.shadow = nullptr;
      d.shadow_size = 0;
      d.depth_scale = d.texel = 0.0;
      if (s.type == 1) {
        double norm = 0.0;
        for (int k = 0; k < 3; ++k)
          norm += s.dir[k] * s.dir[k];
        if (!(std::abs(norm - 1.0) < 1e-6) || !(s.cos_outer >= 0.0) ||
            !(s.cos_inner > s.cos_outer) || !(s.cos_inner <= 1.0))
          return false;
        for (int k = 0; k < 3; ++k)
          d.dir[k] = s.dir[k];
        d.angle_scale = 1.0 / std::max(0.001, s.cos_inner - s.cos_outer);
        d.angle_offset = -s.cos_outer * d.angle_scale;
        d.cos_outer = s.cos_outer;
        d.sin_outer = std::sqrt(std::max(0.0, 1.0 - s.cos_outer * s.cos_outer));
        if (s.shadow_size) {
          if (!s.shadow || s.shadow_size < 2 || ++shadows > kMaxShadowSpots ||
              !(s.shadow_near > 0.0) || !(s.shadow_far > s.shadow_near) ||
              !(s.shadow_tan > 0.0))
            return false;
          for (int k = 0; k < 16; ++k) {
            if (!std::isfinite(s.shadow_mvp[k]))
              return false;
            d.shadow_mvp[k] = s.shadow_mvp[k];
          }
          d.shadow = s.shadow;
          d.shadow_size = s.shadow_size;
          d.depth_scale = 2.0 * s.shadow_far * s.shadow_near /
                          (s.shadow_far - s.shadow_near);
          d.texel = 2.0 * s.shadow_tan / s.shadow_size;
        }
      } else if (s.type == 2) {
        for (int k = 0; k < 3; ++k) {
          if (!std::isfinite(s.end[k]))
            return false;
          d.axis[k] = s.end[k] - s.pos[k];
          d.len2 += d.axis[k] * d.axis[k];
        }
        if (!(d.len2 > 0.0) || !(s.radius > 0.0) || !std::isfinite(s.radius))
          return false;
        d.len = std::sqrt(d.len2);
        d.uax[0] = d.axis[0] / d.len;
        d.uax[1] = d.axis[1] / d.len;
        d.uax[2] = d.axis[2] / d.len;
        d.radius2 = s.radius * s.radius;
      } else if (s.type == 3) {
        if (!(s.width > 0.0) || !(s.height > 0.0) || !std::isfinite(s.width) ||
            !std::isfinite(s.height))
          return false;
        double rn2 = 0.0, un2 = 0.0;
        for (int k = 0; k < 3; ++k) {
          if (!std::isfinite(s.right[k]) || !std::isfinite(s.up[k]))
            return false;
          rn2 += s.right[k] * s.right[k];
          un2 += s.up[k] * s.up[k];
        }
        if (!(rn2 > 1e-12) || !(un2 > 1e-12))
          return false;
        const double inv_r = 1.0 / std::sqrt(rn2);
        const double inv_u = 1.0 / std::sqrt(un2);
        for (int k = 0; k < 3; ++k) {
          d.right[k] = s.right[k] * inv_r;
          d.up[k] = s.up[k] * inv_u;
        }
        double dn2 = s.dir[0] * s.dir[0] + s.dir[1] * s.dir[1] + s.dir[2] * s.dir[2];
        if (std::isfinite(dn2) && dn2 > 1e-12) {
          const double inv_d = 1.0 / std::sqrt(dn2);
          for (int k = 0; k < 3; ++k)
            d.dir[k] = s.dir[k] * inv_d;
        } else {
          // dir 未指定なら right x up を法線とする
          d.dir[0] = d.right[1] * d.up[2] - d.right[2] * d.up[1];
          d.dir[1] = d.right[2] * d.up[0] - d.right[0] * d.up[2];
          d.dir[2] = d.right[0] * d.up[1] - d.right[1] * d.up[0];
          const double nl = std::sqrt(d.dir[0] * d.dir[0] + d.dir[1] * d.dir[1] +
                                      d.dir[2] * d.dir[2]);
          if (!(nl > 1e-12))
            return false;
          for (int k = 0; k < 3; ++k)
            d.dir[k] /= nl;
        }
        d.half_w = 0.5 * s.width;
        d.half_h = 0.5 * s.height;
        d.area_radius = std::hypot(d.half_w, d.half_h);
      }
    }
    count = n;
    return true;
  }

  inline void unproject(double nx, double ny, double z, double out[3]) const {
    const double w =
        1.0 / (inv[12] * nx + inv[13] * ny + inv[14] * z + inv[15]);
    out[0] = (inv[0] * nx + inv[1] * ny + inv[2] * z + inv[3]) * w;
    out[1] = (inv[4] * nx + inv[5] * ny + inv[6] * z + inv[7]) * w;
    out[2] = (inv[8] * nx + inv[9] * ny + inv[10] * z + inv[11]) * w;
  }

  // 画素中心と深度からワールド座標を復元する。
  inline void world(int x, int y, float depth, double out[3]) const {
    unproject((x + 0.5) * step_x - 1.0, 1.0 - (y + 0.5) * step_y, depth, out);
  }

  // タイルが占める視錐台の切片をワールドの箱で囲み、届くライトだけをビットで返す。
  // 落とすのは寄与が厳密に 0 になるライトだけなので、結果は全ライト評価と同じになる。
  uint64_t tile_mask(int tx0, int ty0, int tx1, int ty1, double zmin,
                     double zmax) const {
    const double xs[2] = {tx0 * step_x - 1.0, tx1 * step_x - 1.0};
    const double ys[2] = {1.0 - ty0 * step_y, 1.0 - ty1 * step_y};
    const double zs[2] = {zmin, zmax};
    double lo[3], hi[3];
    for (int k = 0; k < 8; ++k) {
      double p[3];
      unproject(xs[k & 1], ys[(k >> 1) & 1], zs[k >> 2], p);
      for (int a = 0; a < 3; ++a) {
        if (!std::isfinite(p[a]))
          return count == 64 ? ~0ull : ((1ull << count) - 1);
        lo[a] = k ? std::min(lo[a], p[a]) : p[a];
        hi[a] = k ? std::max(hi[a], p[a]) : p[a];
      }
    }
    double center[3], radius2 = 0.0;
    for (int a = 0; a < 3; ++a) {
      // 復元の丸めで境界の画素を取りこぼさないよう、箱をわずかに広げる。
      const double pad = 1e-9 * (1.0 + std::abs(lo[a]) + std::abs(hi[a]));
      lo[a] -= pad;
      hi[a] += pad;
      center[a] = 0.5 * (lo[a] + hi[a]);
      const double half = 0.5 * (hi[a] - lo[a]);
      radius2 += half * half;
    }
    const double radius = std::sqrt(radius2);
    uint64_t mask = 0;
    for (int i = 0; i < count; ++i) {
      const PreparedLight &d = l[i];
      bool hit = true;
      if (d.type == 2) {
        if (d.has_range) {
          double rel[3], along = 0.0;
          for (int a = 0; a < 3; ++a) {
            rel[a] = center[a] - d.pos[a];
            along += rel[a] * d.axis[a];
          }
          const double t = std::clamp(along / d.len2, 0.0, 1.0);
          double dist2 = 0.0;
          for (int a = 0; a < 3; ++a) {
            const double v = rel[a] - t * d.axis[a];
            dist2 += v * v;
          }
          const double reach = d.range + radius;
          hit = dist2 < reach * reach;
        }
      } else if (d.type == 3) {
        if (d.has_range) {
          double dist2 = 0.0;
          for (int a = 0; a < 3; ++a) {
            const double v = center[a] - d.pos[a];
            dist2 += v * v;
          }
          const double reach = d.range + d.area_radius + radius;
          hit = dist2 < reach * reach;
        }
      } else {
        if (d.has_range) {
          double dist2 = 0.0;
          for (int a = 0; a < 3; ++a) {
            const double v =
                std::max({lo[a] - d.pos[a], 0.0, d.pos[a] - hi[a]});
            dist2 += v * v;
          }
          hit = dist2 < d.range2;
        }
        if (hit && d.type == 1) {
          // 箱を包む球が円錐の外側にあれば届かない。
          double rel2 = 0.0, along = 0.0;
          for (int a = 0; a < 3; ++a) {
            const double v = center[a] - d.pos[a];
            rel2 += v * v;
            along += v * d.dir[a];
          }
          const double side = std::sqrt(std::max(0.0, rel2 - along * along));
          hit = d.cos_outer * side - along * d.sin_outer <= radius;
        }
      }
      if (hit)
        mask |= 1ull << i;
    }
    return mask;
  }
};

struct LightTile {
  const PreparedLights *lights;
  uint64_t mask;
};

// 遅延シェーディングが画素ごとに残す、追加ライトの受け側。
struct LightSample {
  float albedo[3]; // テクスチャ × 頂点色 × 係数
  float normal[3]; // 表向きの単位法線
  float shade[3], shift; // フルMToonの影色とテクスチャ適用後のシフト
  bool lit;        // unlit とプローブは追加ライトを受けない
};

// 光源から見た深度と比べ、近傍 4 サンプルの遮蔽を平均する。
static inline double spot_visibility(const PreparedLight &d, const double p[3],
                                     const double n[3], double distance) {
  // 影テクセルは距離に比例して広がるので、法線方向のずらしと深度の余裕も距離に合わせる。
  const double texel = d.texel * distance;
  const double q[3] = {p[0] + n[0] * texel, p[1] + n[1] * texel,
                       p[2] + n[2] * texel};
  const double *m = d.shadow_mvp;
  const double h3 = m[12] * q[0] + m[13] * q[1] + m[14] * q[2] + m[15];
  if (h3 <= 0.0)
    return 1.0;
  const double inv_w = 1.0 / h3;
  const int size = d.shadow_size;
  const double sx =
      ((m[0] * q[0] + m[1] * q[1] + m[2] * q[2] + m[3]) * inv_w + 1.0) * size *
          0.5 -
      0.5;
  const double sy =
      (1.0 - (m[4] * q[0] + m[5] * q[1] + m[6] * q[2] + m[7]) * inv_w) * size *
          0.5 -
      0.5;
  if (!(sx >= 0.0 && sy >= 0.0 && sx < size - 1 && sy < size - 1))
    return 1.0;
  const int ix = int(sx), iy = int(sy);
  const double fx = sx - ix, fy = sy - iy;
  const float z =
      float((m[8] * q[0] + m[9] * q[1] + m[10] * q[2] + m[11]) * inv_w -
            1.5 * texel * d.depth_scale * inv_w * inv_w);
  const float *s0 = d.shadow + iy * size + ix;
  const float *s1 = s0 + size;
  const double omx = 1.0 - fx, omy = 1.0 - fy;
  double amount = 0.0;
  amount += (z <= s0[0]) ? (omx * omy) : 0.0;
  amount += (z <= s0[1]) ? (fx * omy) : 0.0;
  amount += (z <= s1[0]) ? (omx * fy) : 0.0;
  amount += (z <= s1[1]) ? (fx * fy) : 0.0;
  return amount;
}

// 画素に届く追加ライトの放射照度（面の色を掛ける前）を id 順に足し込む。
// n は表向きの単位法線。toon が真なら MToon の明暗ランプで受ける。
template <class Response = std::nullptr_t>
static inline void accumulate_lights(const LightTile &tile, const double p[3],
                                     const double n[3], bool toon, float shift,
                                     float toony_denom, float out[3],
                                     float *shade_light = nullptr,
                                     const pbr::Surface *brdf = nullptr,
                                     Response response = nullptr) {
  constexpr bool custom = !std::is_same_v<Response, std::nullptr_t>;
  out[0] = out[1] = out[2] = 0.f;
  if (shade_light) std::fill_n(shade_light, 3, 0.f);
  const PreparedLights &set = *tile.lights;
  for (uint64_t rest = tile.mask; rest; rest &= rest - 1) {
    const PreparedLight &d = set.l[__builtin_ctzll(rest)];
    double to_light[3], irradiance, ndl, dist = 0.0;
    pbr::V direction{};
    for (int a = 0; a < 3; ++a)
      to_light[a] = d.pos[a] - p[a];
    if (d.type == 2) {
      // 線分上の点光源を端から端まで積分したベクトル照度。管半径で距離を下げ止める。
      double b = 0.0, c = 0.0;
      for (int a = 0; a < 3; ++a) {
        b += to_light[a] * d.axis[a];
        c += to_light[a] * to_light[a];
      }
      double window = 1.0;
      if (d.has_range) {
        const double t = std::clamp(-b / d.len2, 0.0, 1.0);
        const double nearest2 = c + t * (2.0 * b + t * d.len2);
        if (nearest2 >= d.range2)
          continue;
        const double r = nearest2 * d.inv_range2;
        window = 1.0 - r * r;
      }
      const double start = b / d.len, end = start + d.len;
      const double uax0 = d.uax[0], uax1 = d.uax[1], uax2 = d.uax[2];
      double perp[3], height2 = d.radius2;
      perp[0] = to_light[0] - start * uax0;
      perp[1] = to_light[1] - start * uax1;
      perp[2] = to_light[2] - start * uax2;
      height2 += perp[0] * perp[0] + perp[1] * perp[1] + perp[2] * perp[2];
      const double r0 = std::sqrt(height2 + start * start), r1 = std::sqrt(height2 + end * end);
      const double axial = d.len * (end + start) / (r0 * r1 * (r0 + r1));
      // 同じ側の端点では有理化して、ほぼ平行な方向での差し引きを避ける。
      const double lateral = start * end > 0
          ? d.len * (end + start) / (r0 * r1 * (end * r0 + start * r1))
          : (end / r1 - start / r0) / height2;
      double v[3], v2 = 0.0, nv = 0.0;
      v[0] = perp[0] * lateral + uax0 * axial;
      v[1] = perp[1] * lateral + uax1 * axial;
      v[2] = perp[2] * lateral + uax2 * axial;
      v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
      nv = v[0] * n[0] + v[1] * n[1] + v[2] * n[2];
      if (!(v2 > 0.0))
        continue;
      const double vlen = std::sqrt(v2);
      ndl = nv / vlen;
      if (brdf || custom)
        for (int k = 0; k < 3; ++k)
          direction[k] = v[k] / vlen;
      irradiance = vlen * window;
      if (d.shadow)
        dist = std::sqrt(c);
    } else if (d.type == 3) {
      // 矩形エリアライト: MToon には最近接代表点、PBR には解析的矩形立体角拡散 + Karis 代表点鏡面。
      double rel[3] = {p[0] - d.pos[0], p[1] - d.pos[1], p[2] - d.pos[2]};
      const double plane_d =
          rel[0] * d.dir[0] + rel[1] * d.dir[1] + rel[2] * d.dir[2];
      // 矩形の片面（d.dir 側）のみ照射
      if (plane_d <= 0.0)
        continue;
      const double u_proj = std::clamp(
          rel[0] * d.right[0] + rel[1] * d.right[1] + rel[2] * d.right[2],
          -d.half_w, d.half_w);
      const double v_proj = std::clamp(
          rel[0] * d.up[0] + rel[1] * d.up[1] + rel[2] * d.up[2],
          -d.half_h, d.half_h);
      double q[3], lvec[3], d2 = 0.0;
      for (int a = 0; a < 3; ++a) {
        q[a] = d.pos[a] + u_proj * d.right[a] + v_proj * d.up[a];
        lvec[a] = q[a] - p[a];
        d2 += lvec[a] * lvec[a];
      }
      if (d.has_range && d2 >= d.range2)
        continue;
      if (d2 <= 1e-12)
        continue;
      double window = 1.0;
      if (d.has_range) {
        const double r = d2 * d.inv_range2;
        window = 1.0 - r * r;
      }
      dist = std::sqrt(d2);
      const double inv_d = 1.0 / dist;
      const double area = (2.0 * d.half_w) * (2.0 * d.half_h);
      if (brdf) {
        // 解析的 4 頂点 Baum 立体角拡散（LTC 近似の拡散項）
        double corners[4][3];
        const double su[4] = {-d.half_w, d.half_w, d.half_w, -d.half_w};
        const double sv[4] = {-d.half_h, -d.half_h, d.half_h, d.half_h};
        for (int ci = 0; ci < 4; ++ci) {
          double vx = d.pos[0] + su[ci] * d.right[0] + sv[ci] * d.up[0] - p[0];
          double vy = d.pos[1] + su[ci] * d.right[1] + sv[ci] * d.up[1] - p[1];
          double vz = d.pos[2] + su[ci] * d.right[2] + sv[ci] * d.up[2] - p[2];
          const double vl = std::max(1e-12, std::sqrt(vx * vx + vy * vy + vz * vz));
          corners[ci][0] = vx / vl;
          corners[ci][1] = vy / vl;
          corners[ci][2] = vz / vl;
        }
        double diff_vec[3] = {0.0, 0.0, 0.0};
        for (int ci = 0; ci < 4; ++ci) {
          const double *a_c = corners[ci];
          const double *b_c = corners[(ci + 1) & 3];
          const double cx = a_c[1] * b_c[2] - a_c[2] * b_c[1];
          const double cy = a_c[2] * b_c[0] - a_c[0] * b_c[2];
          const double cz = a_c[0] * b_c[1] - a_c[1] * b_c[0];
          const double cl = std::sqrt(cx * cx + cy * cy + cz * cz);
          if (cl > 1e-12) {
            const double cos_ab = std::clamp(
                a_c[0] * b_c[0] + a_c[1] * b_c[1] + a_c[2] * b_c[2], -1.0, 1.0);
            const double ang = std::acos(cos_ab) / cl;
            diff_vec[0] += cx * ang;
            diff_vec[1] += cy * ang;
            diff_vec[2] += cz * ang;
          }
        }
        const double form_factor = std::max(
            0.0, std::abs(diff_vec[0] * n[0] + diff_vec[1] * n[1] +
                          diff_vec[2] * n[2]) /
                     (2.0 * pbr::pi));
        // Karis 反射ベクトル代表点での GGX 鏡面（エネルギー保存スケーリング付き）
        pbr::V refl{};
        for (int k = 0; k < 3; ++k)
          refl[k] = 2.0 * brdf->nv * brdf->normal[k] - brdf->view[k];
        const double rdotn =
            refl[0] * d.dir[0] + refl[1] * d.dir[1] + refl[2] * d.dir[2];
        double rq[3] = {q[0], q[1], q[2]};
        if (rdotn < -1e-6) {
          const double t_hit = -plane_d / rdotn;
          if (t_hit > 0.0) {
            double hx = p[0] + refl[0] * t_hit - d.pos[0];
            double hy = p[1] + refl[1] * t_hit - d.pos[1];
            double hz = p[2] + refl[2] * t_hit - d.pos[2];
            const double ru = std::clamp(
                hx * d.right[0] + hy * d.right[1] + hz * d.right[2], -d.half_w,
                d.half_w);
            const double rv = std::clamp(
                hx * d.up[0] + hy * d.up[1] + hz * d.up[2], -d.half_h, d.half_h);
            for (int k = 0; k < 3; ++k)
              rq[k] = d.pos[k] + ru * d.right[k] + rv * d.up[k];
          }
        }
        double sl[3] = {rq[0] - p[0], rq[1] - p[1], rq[2] - p[2]};
        const double sd2 = sl[0] * sl[0] + sl[1] * sl[1] + sl[2] * sl[2];
        const double sd = std::sqrt(std::max(sd2, kMinLightDistance2));
        pbr::V l_spec = {sl[0] / sd, sl[1] / sd, sl[2] / sd};
        const double spec_nl = std::max(0.0, pbr::dot(brdf->normal, l_spec));
        const double alpha = brdf->rough * brdf->rough;
        const double alpha_p =
            std::clamp(alpha + d.area_radius / (2.0 * sd), 0.002, 1.0);
        const double norm_s = (alpha / alpha_p) * (alpha / alpha_p);
        const double spec_power =
            (window * area / std::max(sd2 + area / pbr::pi, kMinLightDistance2)) *
            norm_s;
        // 拡散寄与
        for (int k = 0; k < 3; ++k) {
          out[k] += float(form_factor * window * d.color[k] * brdf->base[k] *
                          (1.0 - brdf->metal) / pbr::pi);
        }
        // 鏡面寄与（GGX）
        if (spec_nl > 0.0 && spec_power > 0.0) {
          pbr::V h_vec = pbr::unit({brdf->view[0] + l_spec[0],
                                    brdf->view[1] + l_spec[1],
                                    brdf->view[2] + l_spec[2]});
          const double nh = std::clamp(pbr::dot(brdf->normal, h_vec), 0.0, 1.0);
          const double vh = std::clamp(pbr::dot(brdf->view, h_vec), 0.0, 1.0);
          const double fc = std::pow(1.0 - vh, 5);
          const double a2 = alpha_p * alpha_p;
          const double den = nh * nh * (a2 - 1.0) + 1.0;
          const double D = a2 / (pbr::pi * den * den);
          const double vis =
              0.5 /
              std::max(1e-10,
                       spec_nl * std::sqrt(brdf->nv * brdf->nv * (1.0 - a2) + a2) +
                           brdf->nv * std::sqrt(spec_nl * spec_nl * (1.0 - a2) + a2));
          for (int k = 0; k < 3; ++k) {
            const double F = brdf->f0[k] + (1.0 - brdf->f0[k]) * fc;
            out[k] += float(spec_nl * spec_power * d.color[k] * F * D * vis);
          }
        }
        continue;
      }
      // MToon / 非 PBR 向け代表点評価
      if constexpr (custom)
        for (int k = 0; k < 3; ++k)
          direction[k] = lvec[k] * inv_d;
      ndl = (lvec[0] * n[0] + lvec[1] * n[1] + lvec[2] * n[2]) * inv_d;
      const double emitter_cos = std::max(
          0.0, -(lvec[0] * d.dir[0] + lvec[1] * d.dir[1] + lvec[2] * d.dir[2]) *
                   inv_d);
      irradiance =
          (area * emitter_cos / std::max(d2 + area / pbr::pi, kMinLightDistance2)) *
          window;
    } else {
      double d2 = 0.0, nd = 0.0;
      for (int a = 0; a < 3; ++a) {
        d2 += to_light[a] * to_light[a];
        nd += to_light[a] * n[a];
      }
      if (d.has_range && d2 >= d.range2)
        continue;
      if (d2 == 0.0) continue;
      double along = 0.0;
      if (d.type == 1) {
        for (int a = 0; a < 3; ++a)
          along -= to_light[a] * d.dir[a];
        // cos_outer >= 0 なので、スポット背面 (along <= 0) や明らかに円錐外なら sqrt 前に棄却できる。
        if (along <= 0.0)
          continue;
        if (d.cos_outer > 0.0 &&
            along * along < d2 * (d.cos_outer * d.cos_outer) * 0.999999)
          continue;
      }
      if (!custom && !toon && !shade_light && nd <= 0.0)
        continue;
      dist = std::sqrt(d2);
      const double inv_d = 1.0 / dist;
      ndl = nd * inv_d;
      if (brdf || custom)
        for (int k = 0; k < 3; ++k)
          direction[k] = to_light[k] * inv_d;
      irradiance = 1.0 / std::max(d2, kMinLightDistance2);
      if (d.has_range) {
        const double r = d2 * d.inv_range2;
        irradiance *= 1.0 - r * r;
      }
      if (d.type == 1) {
        const double cone = std::clamp(
            along * inv_d * d.angle_scale + d.angle_offset, 0.0, 1.0);
        if (cone <= 0.0)
          continue;
        irradiance *= cone * cone;
      }
    }
    if constexpr (custom) {
      // 入射方向と減衰は共通。透過光には面の裏側からの光も渡す。
      if (d.shadow) irradiance *= spot_visibility(d, p, n, dist);
      response(direction, d.color, irradiance);
      continue;
    }
    float facing =
        toon ? std::clamp(.5f + .5f * (float(ndl) + shift) / toony_denom, 0.f,
                          1.f)
             : std::max(0.f, float(ndl));
    if (facing <= 0.f && !shade_light)
      continue;
    if (d.shadow) {
      const float visibility = spot_visibility(d, p, n, dist);
      if (shade_light) facing *= visibility;
      else irradiance *= visibility;
    }
    if (shade_light) {
      const float shadow = float(irradiance) * (1.f - facing);
      for (int ch = 0; ch < 3; ++ch) shade_light[ch] += d.color[ch] * shadow;
    }
    if (brdf) {
      brdf->direct(direction, d.color, irradiance, out);
      continue;
    }
    const float e = float(irradiance) * facing;
    out[0] += d.color[0] * e;
    out[1] += d.color[1] * e;
    out[2] += d.color[2] * e;
  }
}

// プローブから見える静止面を動的ライトで照らす。可視点は準備済みなので全灯を直接評価。
extern "C" int v4_bounce_lights(const LightDesc *lights, int count, const double *points,
                                const double *normals, int size, float *output) {
  const double identity[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
  PreparedLights prepared;
  if (!prepared.init(lights, count, identity, 1, 1)) return -1;
  const LightTile all{&prepared, count == 64 ? ~uint64_t(0) : (uint64_t(1) << count) - 1};
  for (int i = 0; i < size; ++i)
    accumulate_lights(all, points + 3*i, normals + 3*i, false, 0, 1, output + 3*i);
  return 0;
}

extern "C" int light_desc_size() { return int(sizeof(LightDesc)); }
extern "C" int max_lights() { return kMaxLights; }
