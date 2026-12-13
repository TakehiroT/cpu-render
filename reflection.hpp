// 平面鏡像反射。鏡像カメラで半解像度・1sppの線形HDRバッファを描き、ミップ連鎖で粗さのぼけを作って
// 反射平面上の画素へフレネルで合成する。鏡像パスは反射を無効にした描画コアを
// 一度だけ呼び、主経路から鏡像パスへ戻ることはない。
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

constexpr int kReflectionMaxLevels = 8;
constexpr int kReflectionMaxRipples = 8;
// 平面からこの距離以内の面は反射面自身として扱う（メートル）。
constexpr double kReflectionSurfaceTolerance = 1e-3;
// float32の深度と頂点丸めによるNDC深度の誤差。
constexpr double kReflectionDepthTolerance = 4e-7;

struct RippleEvent {
  float u, v;
  float t0;
  float amplitude;
  float speed;
  float wavelength;
  float decay;
  float reserved;
};

struct Reflector {
  // ---- 入力 ----
  double position[3], normal[3], tangent[3], bitangent[3];
  double half_size[2];
  double mirror_mvp[16];   // 主カメラのMVP × 平面に関する鏡映（行優先）
  float shadow_matrix[16]; // 鏡像NDC → 影マップ
  const Fog *fog;          // 鏡像カメラ用に組んだ霧（なければnullptr）
  float reflectivity, roughness, wetness;
  float puddle_coverage, puddle_scale;
  float ripple_amplitude, ripple_scale, ripple_shift;
  uint32_t seed;
  int width, height; // 鏡像バッファ（出力の半解像度）
  float *sharp;      // RGB=線形HDRの鏡像、A=1/クリップw（背景は0）
  float *glossy;     // RGB=粗さでぼかした鏡像。roughnessが0なら使わない
  // ---- 描画時に導出 ----
  int active;
  const float *blurred; // 濡れた面が映す像。glossyかsharp
  double plane[4];      // 主NDCの(x,y,z,1)に掛けると 平面までの符号付き距離×(1/w)
  double inv_w[4];      // 主NDCの(x,y,z,1)に掛けると 1/w
  double depth_tolerance;
  double on_w[3], on_u[3], on_v[3]; // 平面上の点: (x,y,1)に掛けて 1/w, u/w, v/w
  double eye_u, eye_v, eye_h;
  double focal_px; // 鏡像バッファ上の焦点距離（画素）
  double clip_t[3], clip_b[3], clip_n[3]; // 接線・従接線・法線方向のクリップ(x,y,w)
  // ---- v2: 4層楕円3mm水たまり & リップルイベント拡張 ----
  int shape;        // 0: rect (既定・後方互換), 1: ellipse
  float feather;    // 楕円境界フェザー幅（正規化半径単位）
  float damp_width; // 外周ダンプ帯幅（アルベド暗化のみ・反射ゼロ）
  float f0;         // Schlick F0（>0 なら reflectivity の代わりに使用。水=0.02）
  float time;       // 現在時刻（秒、ripples 評価用）
  int num_ripples;  // 0..kReflectionMaxRipples
  RippleEvent ripples[kReflectionMaxRipples];
};

extern "C" int reflector_struct_size() { return int(sizeof(Reflector)); }

// ---------------------------------------------------------------------------
// 合成側（主経路のタイル内から呼ぶ）
// ---------------------------------------------------------------------------
static inline uint32_t reflection_hash(int32_t x, int32_t y, uint32_t seed) {
  uint32_t h = uint32_t(x) * 0x8da6b343u ^ uint32_t(y) * 0xd8163841u ^
               seed * 0xcb1ab31fu;
  h ^= h >> 13;
  h *= 0x5bd1e995u;
  h ^= h >> 15;
  h *= 0x2c1b3c6du;
  h ^= h >> 12;
  return h;
}

// 格子乱数を5次補間した値ノイズ。値は[0,1]、勾配はノイズ座標あたり。
static inline float reflection_noise(float x, float y, uint32_t seed, float *gx,
                                     float *gy) {
  const float fx0 = std::floor(x), fy0 = std::floor(y);
  const int32_t ix = int32_t(fx0), iy = int32_t(fy0);
  const float fx = x - fx0, fy = y - fy0;
  constexpr float scale = 1.f / 4294967296.f;
  const float a = float(reflection_hash(ix, iy, seed)) * scale;
  const float b = float(reflection_hash(ix + 1, iy, seed)) * scale;
  const float c = float(reflection_hash(ix, iy + 1, seed)) * scale;
  const float d = float(reflection_hash(ix + 1, iy + 1, seed)) * scale;
  const float sx = fx * fx * fx * (fx * (fx * 6.f - 15.f) + 10.f);
  const float sy = fy * fy * fy * (fy * (fy * 6.f - 15.f) + 10.f);
  const float top = a + (b - a) * sx;
  const float bottom = c + (d - c) * sx;
  if (gx) {
    const float dsx = 30.f * fx * fx * (fx * (fx - 2.f) + 1.f);
    const float dsy = 30.f * fy * fy * (fy * (fy - 2.f) + 1.f);
    *gx = ((b - a) + ((d - c) - (b - a)) * sy) * dsx;
    *gy = (bottom - top) * dsy;
  }
  return top + (bottom - top) * sy;
}

struct ReflectionTap {
  int i00, i10, i01, i11;
  float w00, w10, w01, w11;
};

// u,vは[0,1]の画面座標。端は最近傍の画素で止める。
static inline ReflectionTap reflection_tap(float u, float v, int w, int h) {
  const float x = std::clamp(u * w - .5f, 0.f, float(w - 1));
  const float y = std::clamp(v * h - .5f, 0.f, float(h - 1));
  const int ix = std::min(int(x), std::max(0, w - 2));
  const int iy = std::min(int(y), std::max(0, h - 2));
  const float fx = x - ix, fy = y - iy;
  const int x1 = std::min(ix + 1, w - 1), y1 = std::min(iy + 1, h - 1);
  return {4 * (iy * w + ix), 4 * (iy * w + x1), 4 * (y1 * w + ix),
          4 * (y1 * w + x1), (1.f - fx) * (1.f - fy), fx * (1.f - fy),
          (1.f - fx) * fy, fx * fy};
}

static inline void reflection_sample_rgb(const float *image, int w, int h,
                                         float u, float v, float out[3]) {
  const ReflectionTap t = reflection_tap(u, v, w, h);
  for (int k = 0; k < 3; ++k)
    out[k] = image[t.i00 + k] * t.w00 + image[t.i10 + k] * t.w10 +
             image[t.i01 + k] * t.w01 + image[t.i11 + k] * t.w11;
}

// 画面座標(ux,uy)∈[0,1]の位置で反射面が映す色・合成率・濡れ暗化率を求める。
// 平面上の位置は画面座標だけで決まるので、深度は要らない。
static inline bool reflection_eval(const Reflector &r, double ux, double uy,
                                   float mirror[3], float *amount,
                                   float *darken_out = nullptr) {
  if (darken_out)
    *darken_out = 0.f;
  const double nx = 2.0 * ux - 1.0, ny = 1.0 - 2.0 * uy;
  const double iwp = r.on_w[0] * nx + r.on_w[1] * ny + r.on_w[2];
  if (!(iwp > 0.0))
    return false;
  const double wp = 1.0 / iwp;
  const float u = float((r.on_u[0] * nx + r.on_u[1] * ny + r.on_u[2]) * wp);
  const float v = float((r.on_v[0] * nx + r.on_v[1] * ny + r.on_v[2]) * wp);

  const bool v2_mode =
      (r.shape == 1 || r.damp_width > 0.f || r.f0 > 0.f || r.num_ripples > 0);

  // 水たまり: 濡れ度を1へ、粗さを0へ寄せる。
  float puddle = 0.f;
  float wet = r.wetness;
  float damp_darken = 0.f;

  if (r.shape == 1) {
    // 楕円 SDF + ノイズ摂動による 4 層遷移: dry -> damp -> wet film -> puddle
    const float eu = u / float(std::max(1e-6, r.half_size[0]));
    const float ev = v / float(std::max(1e-6, r.half_size[1]));
    float rad = std::sqrt(eu * eu + ev * ev);
    if (r.puddle_scale > 0.f && r.feather > 0.f) {
      const float px = u / r.puddle_scale, py = v / r.puddle_scale;
      const float n =
          (reflection_noise(px, py, r.seed, nullptr, nullptr) * 2.f +
           reflection_noise(px * 2.17f + 31.4f, py * 2.17f - 12.7f, r.seed + 1u,
                            nullptr, nullptr)) *
              (1.f / 3.f) -
          0.5f;
      rad += n * r.feather * 0.35f;
    }
    const float damp_w = std::max(0.f, r.damp_width);
    const float fth = std::max(1e-4f, r.feather);
    if (rad >= 1.f + damp_w) {
      // Layer 0: dry
      *amount = 0.f;
      return true;
    }
    if (rad >= 1.f) {
      // Layer 1: damp（アルベド暗化のみ・反射ゼロ）
      const float t =
          damp_w > 1e-6f ? std::clamp((1.f + damp_w - rad) / damp_w, 0.f, 1.f) : 0.f;
      damp_darken = (t * t * (3.f - 2.f * t)) * 0.35f;
      if (darken_out)
        *darken_out = damp_darken;
      *amount = 0.f;
      return true;
    }
    // Layer 2 & 3: wet film -> puddle
    damp_darken = 0.35f;
    if (darken_out)
      *darken_out = damp_darken;
    const float t = std::clamp((1.f - rad) / fth, 0.f, 1.f);
    puddle = t * t * (3.f - 2.f * t);
    wet = r.wetness * (0.35f + 0.65f * puddle);
  } else {
    if (r.puddle_coverage > 0.f) {
      const float px = u / r.puddle_scale, py = v / r.puddle_scale;
      const float n =
          (reflection_noise(px, py, r.seed, nullptr, nullptr) * 2.f +
           reflection_noise(px * 2.17f + 31.4f, py * 2.17f - 12.7f, r.seed + 1u,
                            nullptr, nullptr)) *
          (1.f / 3.f);
      const float edge0 = 1.f - r.puddle_coverage - .06f;
      const float t = std::clamp((n - edge0) / .12f, 0.f, 1.f);
      puddle = t * t * (3.f - 2.f * t);
    }
    wet = r.wetness + (1.f - r.wetness) * puddle;
  }

  *amount = 0.f;
  if (wet <= 0.f)
    return true;

  float su = float(ux), sv = float(uy);
  const float du = u - float(r.eye_u), dv = v - float(r.eye_v);
  const float eh = float(r.eye_h);
  const float dist = std::sqrt(eh * eh + du * du + dv * dv);
  float cosine = eh / dist;

  float contact_ratio = 1.f;
  const bool need_hit_ratio =
      (r.ripple_amplitude > 0.f || r.num_ripples > 0 || v2_mode);
  if (need_hit_ratio) {
    const ReflectionTap t0 = reflection_tap(su, sv, r.width, r.height);
    const float inv_hit =
        r.sharp[t0.i00 + 3] * t0.w00 + r.sharp[t0.i10 + 3] * t0.w10 +
        r.sharp[t0.i01 + 3] * t0.w01 + r.sharp[t0.i11 + 3] * t0.w11;
    // 視線全長に対する「平面から反射先まで」の割合。接地で0、無限遠で1。
    contact_ratio = std::clamp(1.f - inv_hit * float(wp), 0.f, 1.f);
  }

  float tu = 0.f, tv = 0.f;
  if (r.ripple_amplitude > 0.f) {
    // 流れる2オクターブの高さ場の勾配で法線を傾ける。
    const float qx = u / r.ripple_scale, qy = v / r.ripple_scale;
    float g0x, g0y, g1x, g1y;
    reflection_noise(qx + r.ripple_shift, qy + .37f * r.ripple_shift,
                     r.seed + 7u, &g0x, &g0y);
    reflection_noise(qx * 2.03f - .81f * r.ripple_shift,
                     qy * 2.03f + r.ripple_shift, r.seed + 8u, &g1x, &g1y);
    const float amp = r.ripple_amplitude * wet;
    tu -= amp * (g0x + g1x);
    tv -= amp * (g0y + g1y);
  }
  if (r.num_ripples > 0) {
    constexpr float kTwoPi = 6.28318530717958647692f;
    const int nr = std::min(r.num_ripples, kReflectionMaxRipples);
    for (int k = 0; k < nr; ++k) {
      const RippleEvent &ev = r.ripples[k];
      const float age = r.time - ev.t0;
      if (age <= 0.f || !(ev.amplitude > 0.f) || !(ev.wavelength > 1e-4f))
        continue;
      const float rx = u - ev.u, ry = v - ev.v;
      const float rd = std::hypot(rx, ry);
      if (rd <= 1e-5f)
        continue;
      const float front = ev.speed * age;
      const float diff = rd - front;
      const float sigma = std::max(ev.wavelength * 0.75f, 0.05f);
      const float env = std::exp(-(diff * diff) / (2.f * sigma * sigma)) *
                        std::exp(-std::max(0.f, ev.decay) * age) /
                        (1.f + rd * 2.f);
      const float phase = kTwoPi * diff / ev.wavelength;
      const float slope_r = ev.amplitude * wet * env * std::cos(phase);
      tu -= slope_r * (rx / rd);
      tv -= slope_r * (ry / rd);
    }
  }

  if (tu != 0.f || tv != 0.f) {
    const float inv_len = 1.f / std::sqrt(1.f + tu * tu + tv * tv);
    const float n_t = tu * inv_len, n_b = tv * inv_len, n_n = inv_len;
    // 視線d（視点→面）を傾いた法線で反射し、鏡映空間へ戻した方向。
    const float d_t = du / dist, d_b = dv / dist, d_n = -eh / dist;
    const float dn = d_t * n_t + d_b * n_b + d_n * n_n;
    cosine = std::max(0.f, -dn);
    const float m_t = d_t - 2.f * dn * n_t;
    const float m_b = d_b - 2.f * dn * n_b;
    const float m_n = -(d_n - 2.f * dn * n_n);
    // 面上の点から反射距離だけ進んだ点を鏡像バッファへ投影する。
    const double near_w = (1.0 - contact_ratio) * wp;
    const double far_w = double(contact_ratio) * dist;
    const double cx =
        near_w * nx +
        far_w * (m_t * r.clip_t[0] + m_b * r.clip_b[0] + m_n * r.clip_n[0]);
    const double cy =
        near_w * ny +
        far_w * (m_t * r.clip_t[1] + m_b * r.clip_b[1] + m_n * r.clip_n[1]);
    const double cw =
        near_w +
        far_w * (m_t * r.clip_t[2] + m_b * r.clip_b[2] + m_n * r.clip_n[2]);
    if (cw > 1e-9) {
      su = float(.5 + .5 * cx / cw);
      sv = float(.5 - .5 * cy / cw);
    }
  }

  const float f0_eff = r.f0 > 0.f ? r.f0 : r.reflectivity;
  const float grazing = 1.f - cosine;
  const float g2 = grazing * grazing;
  const float fresnel = f0_eff + (1.f - f0_eff) * g2 * g2 * grazing;
  *amount = fresnel * wet;

  // 接地硬化ミップ選択（v2 モードでは接触点付近ほど sharp へ寄せる）
  reflection_sample_rgb(r.blurred, r.width, r.height, su, sv, mirror);
  if (r.blurred != r.sharp) {
    float sharp_mix = puddle;
    if (v2_mode) {
      const float contact_sharp = 1.f - contact_ratio;
      sharp_mix = std::max(puddle * (1.f - 0.5f * contact_ratio * r.roughness),
                           contact_sharp);
    }
    if (sharp_mix > 0.f) {
      float still[3];
      reflection_sample_rgb(r.sharp, r.width, r.height, su, sv, still);
      for (int c = 0; c < 3; ++c)
        mirror[c] += (still[c] - mirror[c]) * sharp_mix;
    }
  }
  return true;
}

// スーパーサンプリング時は、出力1画素ぶんのサブサンプルで反射の値を共有する。
// 鏡像は出力の半解像度なので細部は失われず、面の輪郭と範囲はサブサンプルごとに判定する。
struct ReflectionTile {
  int x0, y0, ss;
  uint8_t owner[64 * 64]; // 0: 未計算、i+1: 反射面iの値
  float value[64 * 64][5]; // rgb[3], amount, darken
};
static thread_local ReflectionTile reflection_tile;

static inline void reflection_begin_tile(int tx0, int ty0, int ss) {
  ReflectionTile &t = reflection_tile;
  t.x0 = tx0;
  t.y0 = ty0;
  t.ss = ss;
  if (ss > 1)
    std::memset(t.owner, 0, sizeof(t.owner));
}

// タイル内の全不透明画素のNDC箱が、いずれかのアクティブ反射面と交差しうるか保守的に判定する。
// 偽陰性ゼロ（交差可能性があれば必ず true）のため、出力は1ビットも変わらない。
static inline bool reflection_tile_may_hit(const Reflector *reflectors,
                                           int count, int tx0, int ty0,
                                           int tx1, int ty1, int dst_w,
                                           int dst_h, float zmin, float zmax) {
  if (!(zmin <= zmax))
    return false;
  const double nx_lo = 2.0 * (tx0 + 0.5) / dst_w - 1.0;
  const double nx_hi = 2.0 * (tx1 - 0.5) / dst_w - 1.0;
  const double ny_lo = 1.0 - 2.0 * (ty1 - 0.5) / dst_h;
  const double ny_hi = 1.0 - 2.0 * (ty0 + 0.5) / dst_h;
  const double z_lo = double(zmin), z_hi = double(zmax);
  for (int i = 0; i < count; ++i) {
    const Reflector &r = reflectors[i];
    if (!r.active)
      continue;
    const double t0 = r.on_w[0] >= 0.0 ? r.on_w[0] * nx_hi : r.on_w[0] * nx_lo;
    const double t1 = r.on_w[1] >= 0.0 ? r.on_w[1] * ny_hi : r.on_w[1] * ny_lo;
    const double iwp_hi = (t0 + t1) + r.on_w[2];
    const double iwp_eps =
        1e-12 * (std::abs(t0) + std::abs(t1) + std::abs(r.on_w[2]));
    if (!(iwp_hi + iwp_eps > 0.0))
      continue;
    const double s_lo =
        r.plane[3] +
        (r.plane[0] >= 0.0 ? r.plane[0] * nx_lo : r.plane[0] * nx_hi) +
        (r.plane[1] >= 0.0 ? r.plane[1] * ny_lo : r.plane[1] * ny_hi) +
        (r.plane[2] >= 0.0 ? r.plane[2] * z_lo : r.plane[2] * z_hi);
    const double s_hi =
        r.plane[3] +
        (r.plane[0] >= 0.0 ? r.plane[0] * nx_hi : r.plane[0] * nx_lo) +
        (r.plane[1] >= 0.0 ? r.plane[1] * ny_hi : r.plane[1] * ny_lo) +
        (r.plane[2] >= 0.0 ? r.plane[2] * z_hi : r.plane[2] * z_lo);
    const double iw_hi =
        r.inv_w[3] +
        (r.inv_w[0] >= 0.0 ? r.inv_w[0] * nx_hi : r.inv_w[0] * nx_lo) +
        (r.inv_w[1] >= 0.0 ? r.inv_w[1] * ny_hi : r.inv_w[1] * ny_lo) +
        (r.inv_w[2] >= 0.0 ? r.inv_w[2] * z_hi : r.inv_w[2] * z_lo);
    const double tol = kReflectionSurfaceTolerance * std::max(0.0, iw_hi) +
                       r.depth_tolerance +
                       1e-9 * (1.0 + std::abs(s_lo) + std::abs(s_hi));
    if (s_lo <= tol && s_hi >= -tol)
      return true;
  }
  return false;
}

// 不透明面の勝者画素に鏡像を合成する。x,yはサブサンプル座標、depthはそのNDC深度。
static inline void reflection_shade(const Reflector *reflectors, int count,
                                    int x, int y, int dst_w, int dst_h,
                                    float depth, float *rgb) {
  const double ux = (x + .5) / dst_w, uy = (y + .5) / dst_h;
  const double nx = 2.0 * ux - 1.0, ny = 1.0 - 2.0 * uy;
  for (int i = 0; i < count; ++i) {
    const Reflector &r = reflectors[i];
    if (!r.active)
      continue;
    const double s =
        r.plane[0] * nx + r.plane[1] * ny + r.plane[2] * depth + r.plane[3];
    const double iw =
        r.inv_w[0] * nx + r.inv_w[1] * ny + r.inv_w[2] * depth + r.inv_w[3];
    if (std::abs(s) > kReflectionSurfaceTolerance * iw + r.depth_tolerance)
      continue;
    const double iwp = r.on_w[0] * nx + r.on_w[1] * ny + r.on_w[2];
    if (!(iwp > 0.0))
      continue;
    const double u = (r.on_u[0] * nx + r.on_u[1] * ny + r.on_u[2]) / iwp;
    const double v = (r.on_v[0] * nx + r.on_v[1] * ny + r.on_v[2]) / iwp;
    const double pad = (r.shape == 1 && r.damp_width > 0.f)
                           ? (1.0 + double(r.damp_width) + double(r.feather) * 0.2)
                           : 1.0;
    if (std::abs(u) > r.half_size[0] * pad || std::abs(v) > r.half_size[1] * pad)
      continue;

    float local[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    const float *value = local;
    ReflectionTile &tile = reflection_tile;
    bool ready = false;
    if (tile.ss > 1) {
      const int bx = (x - tile.x0) / tile.ss, by = (y - tile.y0) / tile.ss;
      const int slot = by * 64 + bx;
      float *shared = tile.value[slot];
      if (tile.owner[slot] == i + 1) {
        value = shared;
        ready = true;
      } else if (reflection_eval(
                     r, (tile.x0 + bx * tile.ss + .5 * tile.ss) / dst_w,
                     (tile.y0 + by * tile.ss + .5 * tile.ss) / dst_h, shared,
                     shared + 3, shared + 4)) {
        tile.owner[slot] = uint8_t(i + 1);
        value = shared;
        ready = true;
      }
    }
    if (!ready && !reflection_eval(r, ux, uy, local, local + 3, local + 4))
      return;
    const float darken = value[4];
    if (darken > 0.f) {
      const float keep = 1.f - darken;
      for (int c = 0; c < 3; ++c)
        rgb[c] *= keep;
    }
    const float k = value[3];
    if (k == 0.f)
      return;
    for (int c = 0; c < 3; ++c)
      rgb[c] += (value[c] - rgb[c]) * k;
    return;
  }
}

// ---------------------------------------------------------------------------
// 鏡像バッファの生成
// ---------------------------------------------------------------------------
static inline bool reflection_invert4(const double *m, double *out) {
  double a[4][8];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) {
      a[i][j] = m[4 * i + j];
      a[i][4 + j] = i == j ? 1.0 : 0.0;
    }
  for (int col = 0; col < 4; ++col) {
    int pivot = col;
    for (int row = col + 1; row < 4; ++row)
      if (std::abs(a[row][col]) > std::abs(a[pivot][col]))
        pivot = row;
    if (!(std::abs(a[pivot][col]) > 1e-300))
      return false;
    if (pivot != col)
      for (int j = 0; j < 8; ++j)
        std::swap(a[col][j], a[pivot][j]);
    const double inv = 1.0 / a[col][col];
    for (int j = 0; j < 8; ++j)
      a[col][j] *= inv;
    for (int row = 0; row < 4; ++row) {
      if (row == col)
        continue;
      const double f = a[row][col];
      if (f != 0.0)
        for (int j = 0; j < 8; ++j)
          a[row][j] -= f * a[col][j];
    }
  }
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j)
      out[4 * i + j] = a[i][4 + j];
  return true;
}

// 主カメラから反射面が見えるかを調べ、合成用の定数を導出する。
static inline bool reflection_prepare(Reflector &r, const double *mvp) {
  r.active = 0;
  r.blurred = r.sharp;
  if (r.width < 1 || r.height < 1 || !r.sharp)
    return false;
  double inv[16];
  if (!reflection_invert4(mvp, inv) || !(std::abs(inv[14]) > 1e-300))
    return false;
  const double *n = r.normal, *p0 = r.position;
  const double eye[3] = {inv[2] / inv[14], inv[6] / inv[14], inv[10] / inv[14]};
  const double rel[3] = {eye[0] - p0[0], eye[1] - p0[1], eye[2] - p0[2]};
  r.eye_h = n[0] * rel[0] + n[1] * rel[1] + n[2] * rel[2];
  if (!(r.eye_h > 1e-6))
    return false; // 裏側から見た反射面には映さない
  r.eye_u = r.tangent[0] * rel[0] + r.tangent[1] * rel[1] + r.tangent[2] * rel[2];
  r.eye_v =
      r.bitangent[0] * rel[0] + r.bitangent[1] * rel[1] + r.bitangent[2] * rel[2];

  // 範囲の四隅がすべて同じ視錐台面の外なら画面に入らない。
  uint8_t common = 0x3f;
  for (int c = 0; c < 4; ++c) {
    const double su = (c & 1 ? 1.0 : -1.0) * r.half_size[0];
    const double sv = (c & 2 ? 1.0 : -1.0) * r.half_size[1];
    double p[3], h[4];
    for (int k = 0; k < 3; ++k)
      p[k] = p0[k] + su * r.tangent[k] + sv * r.bitangent[k];
    for (int k = 0; k < 4; ++k)
      h[k] = mvp[4 * k] * p[0] + mvp[4 * k + 1] * p[1] + mvp[4 * k + 2] * p[2] +
             mvp[4 * k + 3];
    uint8_t code = 0;
    if (h[0] < -h[3]) code |= 1;
    if (h[0] > h[3]) code |= 2;
    if (h[1] < -h[3]) code |= 4;
    if (h[1] > h[3]) code |= 8;
    if (h[2] < -h[3]) code |= 16;
    if (h[2] > h[3]) code |= 32;
    common &= code;
  }
  if (common)
    return false;

  auto form = [&](const double *axis, double offset, double *out) {
    for (int j = 0; j < 4; ++j)
      out[j] = axis[0] * inv[j] + axis[1] * inv[4 + j] + axis[2] * inv[8 + j] +
               offset * inv[12 + j];
  };
  auto dot3p = [&](const double *axis) {
    return axis[0] * p0[0] + axis[1] * p0[1] + axis[2] * p0[2];
  };
  double uf[4], vf[4];
  form(n, -dot3p(n), r.plane);
  form(r.tangent, -dot3p(r.tangent), uf);
  form(r.bitangent, -dot3p(r.bitangent), vf);
  for (int j = 0; j < 4; ++j)
    r.inv_w[j] = inv[12 + j];
  if (!(std::abs(r.plane[2]) > 1e-300))
    return false;
  r.depth_tolerance = std::abs(r.plane[2]) * kReflectionDepthTolerance;
  // 平面上では z = -(plane·(x,y,1))/plane_z。これを代入してzを消す。
  auto reduce = [&](const double *f, double *out) {
    const double k = f[2] / r.plane[2];
    out[0] = f[0] - k * r.plane[0];
    out[1] = f[1] - k * r.plane[1];
    out[2] = f[3] - k * r.plane[3];
  };
  reduce(r.inv_w, r.on_w);
  reduce(uf, r.on_u);
  reduce(vf, r.on_v);
  r.focal_px = std::sqrt(mvp[4] * mvp[4] + mvp[5] * mvp[5] + mvp[6] * mvp[6]) *
               r.height * .5;
  auto clip_dir = [&](const double *axis, double *out) {
    const int rows[3] = {0, 1, 3};
    for (int k = 0; k < 3; ++k) {
      const double *row = mvp + 4 * rows[k];
      out[k] = row[0] * axis[0] + row[1] * axis[1] + row[2] * axis[2];
    }
  };
  clip_dir(r.tangent, r.clip_t);
  clip_dir(r.bitangent, r.clip_b);
  clip_dir(n, r.clip_n);
  return true;
}

struct ReflectionCut {
  std::vector<double> pos, normal, tangent;
  std::vector<float> uv, normal_uv, color;
  std::vector<uint32_t> keep, cut;
  int state; // 0: そのまま、1: 全部捨てる、2: 分割
};

struct ReflectionArena {
  std::vector<ReflectionCut> cuts;
  std::vector<BatchDesc> descs;
  std::vector<float> rgb, depth, scratch, incoming, passed;
  std::vector<float> stay[kReflectionMaxLevels];
};

// 反射面より奥（裏側）と面自身を除く。面をまたぐ三角形だけ世界座標で切り直す。
static void reflection_clip_batch(const BatchDesc &b, const double *n,
                                  double offset, ReflectionCut &out) {
  out.keep.clear();
  out.cut.clear();
  out.pos.clear();
  out.normal.clear();
  out.tangent.clear();
  out.uv.clear();
  out.normal_uv.clear();
  out.color.clear();
  if (b.n_verts <= 0 || b.n_tris <= 0) {
    out.state = 1;
    return;
  }
  double lo = std::numeric_limits<double>::infinity(), hi = -lo;
  for (int i = 0; i < b.n_verts; ++i) {
    const double d =
        n[0] * b.pos[3 * i] + n[1] * b.pos[3 * i + 1] + n[2] * b.pos[3 * i + 2];
    lo = std::min(lo, d);
    hi = std::max(hi, d);
  }
  if (!(lo <= hi) || lo > offset) { // 非有限値は描画コアの検査へ任せる
    out.state = 0;
    return;
  }
  if (hi <= offset) {
    out.state = 1;
    return;
  }
  out.state = 2;
  struct V {
    double pos[3], normal[3], tangent[4]{}, d;
    float uv[2], normal_uv[2]{}, color[4];
  };
  auto load = [&](uint32_t i) {
    V v;
    for (int k = 0; k < 3; ++k) {
      v.pos[k] = b.pos[3 * i + k];
      v.normal[k] = b.normal[3 * i + k];
    }
    if (b.tangent)
      std::copy_n(b.tangent + 4 * i, 4, v.tangent);
    v.d = n[0] * v.pos[0] + n[1] * v.pos[1] + n[2] * v.pos[2] - offset;
    if (b.normal_uv)
      std::copy_n(b.normal_uv + 2 * i, 2, v.normal_uv);
    v.uv[0] = b.uv[2 * i];
    v.uv[1] = b.uv[2 * i + 1];
    for (int k = 0; k < 4; ++k)
      v.color[k] = b.color[4 * i + k];
    return v;
  };
  auto mix = [](const V &a, const V &c) {
    const double t = a.d / (a.d - c.d);
    V v;
    for (int k = 0; k < 3; ++k) {
      v.pos[k] = a.pos[k] + (c.pos[k] - a.pos[k]) * t;
      v.normal[k] = a.normal[k] + (c.normal[k] - a.normal[k]) * t;
    }
    for (int k = 0; k < 4; ++k)
      v.tangent[k] = a.tangent[k] + (c.tangent[k] - a.tangent[k]) * t;
    v.d = 0.0;
    for (int k = 0; k < 2; ++k) {
      v.uv[k] = float(a.uv[k] + (double(c.uv[k]) - a.uv[k]) * t);
      v.normal_uv[k] = float(a.normal_uv[k] + (double(c.normal_uv[k]) - a.normal_uv[k]) * t);
    }
    for (int k = 0; k < 4; ++k)
      v.color[k] = float(a.color[k] + (double(c.color[k]) - a.color[k]) * t);
    return v;
  };
  auto push = [&](const V &v) {
    out.pos.insert(out.pos.end(), v.pos, v.pos + 3);
    out.normal.insert(out.normal.end(), v.normal, v.normal + 3);
    if (b.tangent)
      out.tangent.insert(out.tangent.end(), v.tangent, v.tangent + 4);
    out.uv.insert(out.uv.end(), v.uv, v.uv + 2);
    if (b.normal_uv)
      out.normal_uv.insert(out.normal_uv.end(), v.normal_uv, v.normal_uv + 2);
    out.color.insert(out.color.end(), v.color, v.color + 4);
  };
  out.keep.reserve(size_t(b.n_tris) * 3);
  for (int t = 0; t < b.n_tris; ++t) {
    const uint32_t *ids = b.indices + 3 * t;
    const uint32_t i0 = ids[0], i1 = ids[1], i2 = ids[2];
    const double d0 = n[0] * b.pos[3 * i0] + n[1] * b.pos[3 * i0 + 1] +
                      n[2] * b.pos[3 * i0 + 2] - offset;
    const double d1 = n[0] * b.pos[3 * i1] + n[1] * b.pos[3 * i1 + 1] +
                      n[2] * b.pos[3 * i1 + 2] - offset;
    const double d2 = n[0] * b.pos[3 * i2] + n[1] * b.pos[3 * i2 + 1] +
                      n[2] * b.pos[3 * i2 + 2] - offset;
    const int inside = (d0 > 0) + (d1 > 0) + (d2 > 0);
    if (inside == 3) {
      out.keep.push_back(i0);
      out.keep.push_back(i1);
      out.keep.push_back(i2);
      continue;
    }
    if (inside == 0)
      continue;
    const V tri[3] = {load(i0), load(i1), load(i2)};
    V poly[4];
    int size = 0;
    for (int i = 0; i < 3; ++i) {
      const V &a = tri[(i + 2) % 3];
      const V &c = tri[i];
      if ((a.d > 0) != (c.d > 0))
        poly[size++] = mix(a, c);
      if (c.d > 0)
        poly[size++] = c;
    }
    const uint32_t base = uint32_t(out.pos.size() / 3);
    for (int i = 0; i < size; ++i)
      push(poly[i]);
    for (int i = 1; i + 1 < size; ++i) {
      out.cut.push_back(base);
      out.cut.push_back(base + uint32_t(i));
      out.cut.push_back(base + uint32_t(i + 1));
    }
  }
}

static void reflection_parallel(size_t count, void *context,
                                void (*work)(void *, size_t), bool parallel) {
#ifdef __APPLE__
  if (parallel && count > 1) {
    raster_apply(count, context, work);
    return;
  }
#else
  (void)parallel;
#endif
  for (size_t i = 0; i < count; ++i)
    work(context, i);
}

constexpr int kReflectionChannels = 5;
constexpr float kReflectionLodBias = 3.f;

// 4タップ前後のテント窓で一段縮小する。奇数辺でも画面座標がずれない。
static void reflection_downsample(const float *src, int sw, int sh, float *dst,
                                  int dw, int dh, std::vector<float> &scratch) {
  constexpr int C = kReflectionChannels;
  struct Taps {
    int first, count;
    float weight[6];
  };
  auto build = [](int s, int d, std::vector<Taps> &taps) {
    taps.resize(size_t(d));
    const double ratio = double(s) / d;
    for (int i = 0; i < d; ++i) {
      const double center = (i + .5) * ratio;
      const int lo = std::max(0, int(std::floor(center - ratio - .5)) + 1);
      const int hi = std::min(s - 1, int(std::ceil(center + ratio - .5)) - 1);
      Taps &t = taps[i];
      t.first = lo;
      t.count = 0;
      double sum = 0.0;
      for (int j = lo; j <= hi && t.count < 6; ++j) {
        const double w = std::max(0.0, 1.0 - std::abs(j + .5 - center) / ratio);
        t.weight[t.count++] = float(w);
        sum += w;
      }
      if (t.count == 0 || !(sum > 0.0)) {
        t.first = std::clamp(int(center), 0, s - 1);
        t.count = 1;
        t.weight[0] = 1.f;
        sum = 1.0;
      }
      for (int k = 0; k < t.count; ++k)
        t.weight[k] = float(t.weight[k] / sum);
    }
  };
  std::vector<Taps> tx, ty;
  build(sw, dw, tx);
  build(sh, dh, ty);
  scratch.resize(size_t(dw) * sh * C);
  struct Ctx {
    const float *src;
    float *dst, *mid;
    const Taps *tx, *ty;
    int sw, dw;
  } ctx{src, dst, scratch.data(), tx.data(), ty.data(), sw, dw};
  const bool parallel = int64_t(dw) * sh >= 16384;
  reflection_parallel(
      size_t(sh), &ctx,
      [](void *p, size_t y) {
        const Ctx &c = *static_cast<Ctx *>(p);
        const float *row = c.src + y * size_t(c.sw) * C;
        float *out = c.mid + y * size_t(c.dw) * C;
        for (int x = 0; x < c.dw; ++x) {
          const Taps &t = c.tx[x];
          float acc[C] = {};
          for (int k = 0; k < t.count; ++k) {
            const float *px = row + C * (t.first + k);
            for (int ch = 0; ch < C; ++ch)
              acc[ch] += px[ch] * t.weight[k];
          }
          std::memcpy(out + C * x, acc, sizeof(acc));
        }
      },
      parallel);
  reflection_parallel(
      size_t(dh), &ctx,
      [](void *p, size_t y) {
        const Ctx &c = *static_cast<Ctx *>(p);
        const Taps &t = c.ty[y];
        float *out = c.dst + y * size_t(c.dw) * C;
        std::fill(out, out + size_t(c.dw) * C, 0.f);
        for (int k = 0; k < t.count; ++k) {
          const float *row = c.mid + size_t(t.first + k) * c.dw * C;
          const float w = t.weight[k];
          for (int x = 0; x < c.dw * C; ++x)
            out[x] += row[x] * w;
        }
      },
      parallel);
}

// 粗さによるぼけを作る。鏡像の各画素は、反射距離で決まるぼけ半径に合うミップへ自分の色を置く。
// 細かいレベルから順に重ね、手前（反射距離の短い）像が奥の像を隠す。
// 受け取る側の半径で一律にぼかすと、遠景の広い半径が近くの物体を拾って輪郭の外へにじむ。
//
// 各レベルの画素は [残す色×重み(3), 残す重み, 届いた重み] を持つ。届いた重みのうち
// 残さなかった分は次の粗いレベルへ送る。縮小で混ざった画素のミップ番号は 2^(-3·番号) の
// 平均から戻し、反射距離の短い側へ寄せる。単純平均では小さな近景が遠景に引かれてぼけすぎる。
static void reflection_blur(Reflector &r, ReflectionArena &arena) {
  constexpr int C = kReflectionChannels;
  const int w = r.width, h = r.height;
  int lw[kReflectionMaxLevels], lh[kReflectionMaxLevels];
  int levels = 0;
  for (int cw = w, ch = h; levels < kReflectionMaxLevels;) {
    lw[levels] = cw;
    lh[levels] = ch;
    ++levels;
    if (std::min(cw, ch) < 8)
      break;
    cw = (cw + 1) / 2;
    ch = (ch + 1) / 2;
  }
  struct Ctx {
    const Reflector *r;
    const float *incoming;
    float *stay, *passed;
    int w, h, level;
    bool last;
    double spread;
    const int *lw, *lh;
    const std::vector<float> *stays;
    int levels;
  };
  Ctx ctx{&r, nullptr, nullptr, nullptr, w, h, 0, levels == 1,
          double(r.roughness) * r.roughness * r.focal_px, lw, lh, arena.stay,
          levels};

  // レベル0: 反射距離からミップ番号を決める。半径1テクセルまでは元の双線形フィルタで扱う。
  arena.stay[0].resize(size_t(w) * h * C);
  arena.passed.resize(size_t(w) * h * C);
  ctx.stay = arena.stay[0].data();
  ctx.passed = arena.passed.data();
  reflection_parallel(
      size_t(h), &ctx,
      [](void *p, size_t row) {
        const Ctx &c = *static_cast<Ctx *>(p);
        const Reflector &r = *c.r;
        const int y = int(row);
        const double ny = 1.0 - 2.0 * (y + .5) / c.h;
        for (int x = 0; x < c.w; ++x) {
          const size_t i = size_t(y) * c.w + x;
          const double nx = 2.0 * (x + .5) / c.w - 1.0;
          const float *src = r.sharp + 4 * i;
          // 視線全長に対する「平面から反射先まで」の割合。接地で0、無限遠で1。
          const double iwp = r.on_w[0] * nx + r.on_w[1] * ny + r.on_w[2];
          const double ratio =
              iwp > 0.0 ? std::clamp(1.0 - src[3] / iwp, 0.0, 1.0) : 1.0;
          const float lod = float(std::log2(std::max(1.0, c.spread * ratio)));
          const float a = c.last ? 1.f : std::clamp(1.f - lod, 0.f, 1.f);
          float *stay = c.stay + C * i, *pass = c.passed + C * i;
          for (int k = 0; k < 3; ++k) {
            stay[k] = src[k] * a;
            pass[k] = src[k] * (1.f - a);
          }
          stay[3] = a;
          stay[4] = 1.f;
          pass[3] = 1.f - a;
          pass[4] = (1.f - a) * std::exp2(-kReflectionLodBias * lod);
        }
      },
      int64_t(w) * h >= 16384);

  for (int l = 1; l < levels; ++l) {
    const size_t count = size_t(lw[l]) * lh[l];
    arena.incoming.resize(count * C);
    reflection_downsample(arena.passed.data(), lw[l - 1], lh[l - 1],
                          arena.incoming.data(), lw[l], lh[l], arena.scratch);
    arena.stay[l].resize(count * C);
    ctx.incoming = arena.incoming.data();
    ctx.stay = arena.stay[l].data();
    ctx.passed = arena.passed.data();
    ctx.w = lw[l];
    ctx.h = lh[l];
    ctx.level = l;
    ctx.last = (l == levels - 1);
    reflection_parallel(
        size_t(lh[l]), &ctx,
        [](void *p, size_t row) {
          const Ctx &c = *static_cast<Ctx *>(p);
          const size_t row_off = row * size_t(c.w);
          const float *in = c.incoming + row_off * C;
          float *stay = c.stay + row_off * C;
          float *pass = c.passed + row_off * C;
          const float next_l = float(c.level + 1);
          for (int x = 0; x < c.w; ++x, in += C, stay += C, pass += C) {
            const float weight = in[3];
            const float lod =
                (weight > 1e-12f && in[4] > 0.f)
                    ? -std::log2(in[4] / weight) / kReflectionLodBias
                    : float(kReflectionMaxLevels);
            const float a = c.last ? 1.f : std::clamp(next_l - lod, 0.f, 1.f);
            for (int k = 0; k < 4; ++k) {
              stay[k] = in[k] * a;
              pass[k] = in[k] * (1.f - a);
            }
            stay[4] = weight;
            pass[4] = in[4] * (1.f - a);
          }
        },
        count >= 8192);
  }
  ctx.w = w;
  ctx.h = h;

  // 細かいレベルから重ねて半解像度の像へ戻す。
  reflection_parallel(
      size_t(h), &ctx,
      [](void *p, size_t row) {
        const Ctx &c = *static_cast<Ctx *>(p);
        const int y = int(row);
        const float v = (y + .5f) / c.h;
        for (int x = 0; x < c.w; ++x) {
          const float u = (x + .5f) / c.w;
          float acc[3] = {0.f, 0.f, 0.f};
          float through = 1.f;
          for (int l = 0; l < c.levels && through > 1e-3f; ++l) {
            const float *img = c.stays[l].data();
            float px[C];
            if (l == 0) {
              std::memcpy(px, img + C * (size_t(y) * c.w + x), sizeof(px));
            } else {
              const ReflectionTap t = reflection_tap(u, v, c.lw[l], c.lh[l]);
              // reflection_tapは4チャンネル用の添字を返す。
              const int s = C, q = 4;
              for (int k = 0; k < C; ++k)
                px[k] = img[t.i00 / q * s + k] * t.w00 +
                        img[t.i10 / q * s + k] * t.w10 +
                        img[t.i01 / q * s + k] * t.w01 +
                        img[t.i11 / q * s + k] * t.w11;
            }
            if (px[4] > 1e-12f) {
              const float scale = through / px[4];
              acc[0] += px[0] * scale;
              acc[1] += px[1] * scale;
              acc[2] += px[2] * scale;
              through *= 1.f - std::min(1.f, px[3] / px[4]);
            }
          }
          const float norm = through < 1.f ? 1.f / (1.f - through) : 0.f;
          float *out = c.r->glossy + 4 * (size_t(y) * c.w + x);
          out[0] = acc[0] * norm;
          out[1] = acc[1] * norm;
          out[2] = acc[2] * norm;
          out[3] = 0.f;
        }
      },
      int64_t(w) * h >= 16384);
  r.blurred = r.glossy;
}

// 反射面の鏡像バッファ（とぼかした像）を作る。0: 成功（画面に入らない面はactive=0）、-1: 入力不正。
extern "C" int render_reflection(const SceneRenderParams *main, Reflector *r) {
  const auto &P = *main;
  if (!reflection_prepare(*r, P.mvp))
    return 0;
  static thread_local ReflectionArena arena;

  // 1. 反射面より表側の形状だけを集める。鏡映で面の向きが逆になるため表裏判定を反転する。
  const double offset = r->normal[0] * r->position[0] +
                        r->normal[1] * r->position[1] +
                        r->normal[2] * r->position[2] +
                        kReflectionSurfaceTolerance;
  if (int(arena.cuts.size()) < P.num_batches)
    arena.cuts.resize(size_t(P.num_batches));
  struct ClipCtx {
    const BatchDesc *batches;
    const double *normal;
    double offset;
    ReflectionCut *cuts;
  } clip{P.batches, r->normal, offset, arena.cuts.data()};
  reflection_parallel(
      size_t(P.num_batches), &clip,
      [](void *p, size_t i) {
        const ClipCtx &c = *static_cast<ClipCtx *>(p);
        reflection_clip_batch(c.batches[i], c.normal, c.offset, c.cuts[i]);
      },
      true);
  arena.descs.clear();
  for (int i = 0; i < P.num_batches; ++i) {
    const ReflectionCut &cut = arena.cuts[i];
    if (cut.state == 1)
      continue;
    BatchDesc d = P.batches[i];
    d.first_id = 0;
    d.owner_idx = -1;
    d.mirrored = !d.mirrored;
    if (cut.state == 0) {
      arena.descs.push_back(d);
      continue;
    }
    if (!cut.keep.empty()) {
      d.indices = cut.keep.data();
      d.n_tris = int(cut.keep.size() / 3);
      arena.descs.push_back(d);
    }
    if (!cut.cut.empty()) {
      d.pos = cut.pos.data();
      d.normal = cut.normal.data();
      d.uv = cut.uv.data();
      d.color = cut.color.data();
      d.normal_uv = cut.normal_uv.empty() ? nullptr : cut.normal_uv.data();
      d.tangent = cut.tangent.empty() ? nullptr : cut.tangent.data();
      // 交点を含む別の頂点列になるため、元のコーナー番号は使えない。
      d.source_vertices = nullptr;
      d.indices = cut.cut.data();
      d.n_verts = int(cut.pos.size() / 3);
      d.n_tris = int(cut.cut.size() / 3);
      arena.descs.push_back(d);
    }
  }

  // 2. 同じ描画コアを半解像度・1sppで呼ぶ。反射は渡さないので入れ子にならない。
  const int w = r->width, h = r->height;
  arena.rgb.resize(size_t(w) * h * 3);
  arena.depth.resize(size_t(w) * h);
  SceneRenderParams M = P;
  M.out_width = w;
  M.out_height = h;
  M.ss = 1;
  std::memcpy(M.mvp, r->mirror_mvp, sizeof(M.mvp));
  std::memcpy(M.shadow_matrix, r->shadow_matrix, sizeof(M.shadow_matrix));
  M.fog = r->fog;
  M.batches = arena.descs.data();
  M.num_batches = int(arena.descs.size());
  M.num_owners = 0;
  M.do_blend = 1;
  M.probe_owner_idx = -1;
  M.out_rgb_u8 = nullptr;
  M.out_hdr = nullptr;
  M.out_depth = nullptr;
  M.aov = nullptr;
  M.karis = 0;
  M.out_owner_vis = nullptr;
  M.out_probe_hit = nullptr;
  M.out_full_depth = arena.depth.data();
  M.out_full_ids = nullptr;
  M.out_full_rgb = arena.rgb.data();
  M.reflectors = nullptr;
  M.num_reflectors = 0;
  if (render_scene_tiled(&M) != 0)
    return -1;

  // 3. RGBA化。霧は鏡像の視点から面までの仮想区間ぶんを取り除き、面から先だけを残す。
  struct PackCtx {
    const Reflector *r;
    const float *rgb, *depth;
    float *out;
    int w, h;
  };
  PackCtx pack{r, arena.rgb.data(), arena.depth.data(), r->sharp, w, h};
  reflection_parallel(
      size_t(h), &pack,
      [](void *p, size_t row) {
        const PackCtx &c = *static_cast<PackCtx *>(p);
        const Reflector &r = *c.r;
        const int y = int(row);
        const double ny = 1.0 - 2.0 * (y + .5) / c.h;
        for (int x = 0; x < c.w; ++x) {
          const size_t i = size_t(y) * c.w + x;
          const double nx = 2.0 * (x + .5) / c.w - 1.0;
          const float z = c.depth[i];
          float *out = c.out + 4 * i;
          std::copy_n(c.rgb + 3 * i, 3, out);
          const double iw =
              std::isfinite(z)
                  ? r.inv_w[0] * nx + r.inv_w[1] * ny + r.inv_w[2] * z + r.inv_w[3]
                  : 0.0;
          out[3] = float(std::max(0.0, iw));
        }
      },
      int64_t(w) * h >= 16384);

  // 4. 粗さがあればミップ連鎖でぼかした像を作る。
  if (r->roughness > 0.f && r->glossy)
    reflection_blur(*r, arena);
  r->active = 1;
  return 0;
}
