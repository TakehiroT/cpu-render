// タイルベース並列ラスタライザ（TBDR + Tile-Local Deferred Shading + Fog Fusion +
// 超スリム DepthOnly 並列パイプライン + 光束カリング）
#pragma once
#include "parallel.hpp"
#include "v4_types.hpp"
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <limits>
#include <vector>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

// 反射面の合成は reflection.hpp に置く。主経路は不透明面の勝者画素から呼ぶだけにする。
struct Reflector;
static inline void reflection_shade(const Reflector *reflectors, int count,
                                    int x, int y, int dst_w, int dst_h,
                                    float depth, float *rgb);
static inline void reflection_begin_tile(int tx0, int ty0, int ss);
static inline bool reflection_tile_may_hit(const Reflector *reflectors,
                                           int count, int tx0, int ty0,
                                           int tx1, int ty1, int dst_w,
                                           int dst_h, float zmin, float zmax);

// BatchDesc: Python/scene_draw から渡す1プリミティブ分の描画記述子
struct BatchDesc {
  const double *pos;       // n_verts * 3 (float64)
  const double *normal;    // n_verts * 3 (float64)
  const float *uv;         // n_verts * 2 (float32)
  const float *color;      // n_verts * 4 (float32)
  const uint32_t *indices; // n_tris * 3
  int n_verts;
  int n_tris;
  int first_id;
  int owner_idx;
  int mirrored;
  const Material *mat;
  const double *tangent; // n_verts * 4 (xyz + 従接線の符号)。法線マップ用、なければ nullptr
  float uv_time;         // MToon のUVアニメーションに使う秒
  const float *normal_uv; // 通常のUVと異なる場合だけ設定する
  const double *outline_normal; // v2: カスタム輪郭線法線 (n_verts * 3) または nullptr
  const float *outline_width;   // v2: 頂点別輪郭線幅係数 (n_verts) または nullptr
  const uint32_t *source_vertices; // 面別UV展開前の頂点番号。展開していない場合は nullptr。
  int source_count, source_group; // 元の頂点数、同一の配置・プリミティブに属するバッチの共通番号
};

struct SceneRenderParams {
  int out_width;
  int out_height;
  int ss;
  float background[3];
  float light[3];
  float light_color[3];
  float ambient;
  float diffuse;
  const float *shadow;
  int shadow_size;
  float shadow_matrix[16];
  float shadow_bias;
  const Fog *fog;
  double mvp[16]; // row-major 4x4
  const BatchDesc *batches;
  int num_batches;
  int num_owners;
  int do_blend;
  int probe_owner_idx; // -1 = normal render, >=0 = probe mode for owner_idx
  uint8_t *out_rgb_u8;
  uint8_t *out_owner_vis;
  int *out_probe_hit;
  float *out_full_depth;
  int32_t *out_full_ids;
  float *out_full_rgb;
  float *out_hdr; // 解像済みのリニア RGB、出力画素ごとに3要素
  int karis;
  const LightDesc *lights; // id 順。0 灯なら追加ライトの経路を通らない
  int num_lights;
  const Reflector *reflectors; // 鏡像バッファを持つ反射面。nullptr なら合成しない
  int num_reflectors;
  float *out_depth; // 出力解像度の最も手前のNDC深度。空の画素は遠面1。
  const pbr::Map *environment;
  float environment_strength;
  AovPixel *aov;
  int pixel_shading; // 0: 全サブサンプル個別にシェーディング（既定・ビット互換）、1: 2x2面内部は画素中心1回（MSAA相当）
  int diffuse_albedo; // 間接光の取得時だけ AOV から金属・非照明成分を除く。
  // v2: 解析カプセル接地 AO + パネル別タイルシザー
  const CapsuleCollider *ao_capsules;
  int num_ao_capsules;
  float ao_strength;
  int scissor[4]; // [x0, y0, x1, y1] 出力画素単位。全0なら全画面。
  float softness, spec_aa;
  const float *layer_exposure; // 背景と各バッチの露出倍率。AOVと同じく背景は0番。
};

extern "C" int scene_params_layout_matches(size_t bytes, size_t hdr, size_t karis,
                                           size_t material, size_t target, size_t batch,
                                           size_t depth, size_t env, size_t mip, size_t mr,
                                           size_t exposure) {
  return bytes == sizeof(SceneRenderParams) &&
         hdr == offsetof(SceneRenderParams, out_hdr) &&
         karis == offsetof(SceneRenderParams, karis) && material == sizeof(Material) &&
         target == sizeof(Target) && batch == sizeof(BatchDesc) &&
         depth == offsetof(SceneRenderParams,out_depth) && env == offsetof(SceneRenderParams,environment) &&
         mip == offsetof(Material,mipmapped) && mr == offsetof(Material,metal_rough) &&
         exposure == offsetof(SceneRenderParams, layer_exposure);
}

// スリムなカラー用 SetupTri（int32 固定小数点座標＋頂点インデックス参照で 120B に圧縮）
struct SetupTri {
  int32_t px[3], py[3];
  int32_t dx[3], dy[3];
  int64_t area;
  double rw[3], z[3];
  double normal_variance;
  uint32_t vidx[3];
  int16_t xmin, ymin, xmax, ymax;
  int32_t tri_id;
  int32_t batch_idx;
  int32_t owner_idx;
  int8_t bias[3];
  uint8_t front;
  uint8_t probe;
};

namespace v4 {
inline double normal_variance(const SetupTri &tri, const Vertex *verts);
}

// 超スリムな DepthOnly 用構造体（MASK用属性を分離して 96B に圧縮）
struct DepthVert {
  float clip[4];
};

struct DepthMaskInfo {
  int32_t batch_idx;
  double rw[3];
  float uv[3][2];
  float alpha[3];
};

struct DepthSetupTri {
  int32_t px[3], py[3];
  int32_t dx[3], dy[3];
  int64_t area;
  double z[3];
  int16_t xmin, ymin, xmax, ymax;
  int8_t bias[3];
  int32_t mask_idx; // -1 = 不透明, >=0 = mask_infos[mask_idx]
};

// 透視補間したUVの商の微分を三角形の重心で計算する。dx/dyは1画素分の辺関数差。
class MipScope {
  TextureGradient gradient{};
  const TextureGradient *previous = nullptr;
  bool active;
  template<class Tri, class UV>
  void set(const Tri &tri, const double *rw, UV uv, int face) {
    double w = rw[0]+rw[1]+rw[2];
    for (int c = 0; c < 2; ++c) {
      const double center = (rw[0]*uv(0,c)+rw[1]*uv(1,c)+rw[2]*uv(2,c))/w;
      double *d = c == 0 ? gradient.du : gradient.dv;
      for (int i = 0; i < 3; ++i) {
        const double factor = 3.0 * rw[i] * (uv(i,c)-center) / (w * double(tri.area));
        d[0] += tri.dx[i]*factor; d[1] += tri.dy[i]*factor;
      }
    }
    gradient.face = face;
    previous = texture_gradient;
    texture_gradient = &gradient;
  }
 public:
  MipScope(bool use, const SetupTri &tri, const Vertex *verts) : active(use) {
    if (use) set(tri,tri.rw,[&](int i,int c){return verts[tri.vidx[i]].uv[c];},
                 int(verts[tri.vidx[0]].color[3]));
  }
  MipScope(bool use, const DepthSetupTri &tri, const DepthMaskInfo &mi) : active(use) {
    if (use) set(tri,mi.rw,[&](int i,int c){return mi.uv[i][c];},int(mi.alpha[0]));
  }
  ~MipScope() { if (active) texture_gradient = previous; }
};

static inline uint8_t clip_outcode_f4(const float c[4]) {
  const float w = c[3];
  uint8_t out = 0;
  if (c[0] < -w) out |= 1;
  if (c[0] >  w) out |= 2;
  if (c[1] < -w) out |= 4;
  if (c[1] >  w) out |= 8;
  if (c[2] < -w) out |= 16;
  if (c[2] >  w) out |= 32;
  return out;
}

static inline float dist_plane_f4(const float c[4], int plane) {
  return c[3] + (plane % 2 == 0 ? c[plane / 2] : -c[plane / 2]);
}

static inline bool setup_triangle(SetupTri &out, const Vertex *verts,
                                  uint32_t v0, uint32_t v1, uint32_t v2,
                                  int dst_w, int dst_h, const Material &mat,
                                  int tri_id, int batch_idx, int owner_idx,
                                  bool mirrored, uint8_t probe) {
  uint32_t vi[3] = {v0, v1, v2};
  Point p[3];
  for (int i = 0; i < 3; ++i) {
    const auto &h = verts[vi[i]].clip;
    if (h[3] <= 0.f)
      return false;
    p[i] = {
        std::llround((1.0 + double(h[0]) / h[3]) * dst_w * subpixel / 2.0),
        std::llround((1.0 - double(h[1]) / h[3]) * dst_h * subpixel / 2.0)};
  }
  int64_t area = edge(p[0], p[1], p[2]);
  const bool front = (area < 0) != mirrored;
  if (area == 0 || (!front && !mat.double_sided))
    return false;
  if (area < 0) {
    std::swap(p[1], p[2]);
    std::swap(vi[1], vi[2]);
    area = -area;
  }
  const int xmin =
      std::max(0, int(std::min({p[0].x, p[1].x, p[2].x}) / subpixel));
  const int ymin =
      std::max(0, int(std::min({p[0].y, p[1].y, p[2].y}) / subpixel));
  const int xmax = std::min(
      dst_w - 1, int(std::max({p[0].x, p[1].x, p[2].x}) / subpixel));
  const int ymax = std::min(
      dst_h - 1, int(std::max({p[0].y, p[1].y, p[2].y}) / subpixel));
  if (xmin > xmax || ymin > ymax)
    return false;

  out.area = area;
  out.xmin = int16_t(xmin);
  out.ymin = int16_t(ymin);
  out.xmax = int16_t(xmax);
  out.ymax = int16_t(ymax);
  out.tri_id = tri_id;
  out.batch_idx = batch_idx;
  out.owner_idx = owner_idx;
  out.front = front ? 1 : 0;
  out.probe = probe;

  for (int i = 0; i < 3; ++i) {
    const auto &v = verts[vi[i]];
    out.px[i] = int32_t(p[i].x);
    out.py[i] = int32_t(p[i].y);
    out.vidx[i] = vi[i];
    out.rw[i] = 1.0 / v.clip[3];
    out.z[i] = mat.depth_bias != 0.f
                   ? v.clip[2] * out.rw[i] - double(mat.depth_bias)
                   : v.clip[2] * out.rw[i];
    const Point &pa = p[(i + 1) % 3];
    const Point &pb = p[(i + 2) % 3];
    out.bias[i] = top_left(pa, pb) ? 0 : -1;
    out.dx[i] = int32_t(-(pb.y - pa.y) * subpixel);
    out.dy[i] = int32_t((pb.x - pa.x) * subpixel);
  }
  // 法線の勾配は三角形の全サンプルで共通。PBR材質の粗さテクスチャは画素ごとに読む。
  const bool needs_variance = mat.pbr || (mat.mode == 3 && mat.style && mat.style->spec_aa > 0);
  out.normal_variance = needs_variance ? v4::normal_variance(out, verts) : 0.;
  return true;
}

template <typename StepT>
static inline bool scanline_span(const int64_t e_row[3], const StepT dx[3],
                                 const int8_t bias[3], int width_minus_1,
                                 int &k_lo, int &k_hi) {
  int lo = 0;
  int hi = width_minus_1;
  for (int i = 0; i < 3; ++i) {
    const int64_t v = e_row[i] + bias[i];
    const int64_t s = int64_t(dx[i]);
    if (s == 0) {
      if (v < 0)
        return false;
    } else if (s > 0) {
      if (v < 0) {
        int64_t need = (-v + s - 1) / s;
        if (need > hi)
          return false;
        if (int(need) > lo)
          lo = int(need);
      }
    } else {
      if (v < 0)
        return false;
      int64_t lim = v / (-s);
      if (lim < hi)
        hi = int(lim);
    }
  }
  if (lo > hi)
    return false;
  k_lo = lo;
  k_hi = hi;
  return true;
}

#include "mtoon.hpp"

static inline bool needs_tangent_frame(const BatchDesc &batch) {
  const Material &mat = *batch.mat;
  return v4::needs_strands(batch) || (batch.tangent && (mat.mode == 3 || mat.pbr) &&
         (mat.normal.pixels || (mat.style && mat.style->role == v4::Hair)));
}

// ============================================================================
// ARM64 NEON SIMD 4画素並列スパンラスタライズ（IEEE-754 ビット完全一致）
// ============================================================================
static inline void raster_prepass_span(int64_t e0, int64_t e1, int64_t e2,
                                       const int32_t dx[3], const double z[3],
                                       double area_d, float *drow,
                                       int32_t *wrow, int32_t slot_i,
                                       int count) {
  int k = 0;
#if defined(__aarch64__)
  if (count >= 4) {
    const int64_t dx0 = dx[0], dx1 = dx[1], dx2 = dx[2];
    const float64x2_t vz0 = vdupq_n_f64(z[0]);
    const float64x2_t vz1 = vdupq_n_f64(z[1]);
    const float64x2_t vz2 = vdupq_n_f64(z[2]);
    const float64x2_t varea = vdupq_n_f64(area_d);
    const int32x4_t vslot = vdupq_n_s32(slot_i);
    const int64x2_t vstep0 = vdupq_n_s64(dx0 * 4);
    const int64x2_t vstep1 = vdupq_n_s64(dx1 * 4);
    const int64x2_t vstep2 = vdupq_n_s64(dx2 * 4);
    const int64_t a0[4] = {e0, e0 + dx0, e0 + dx0 * 2, e0 + dx0 * 3};
    const int64_t a1[4] = {e1, e1 + dx1, e1 + dx1 * 2, e1 + dx1 * 3};
    const int64_t a2[4] = {e2, e2 + dx2, e2 + dx2 * 2, e2 + dx2 * 3};
    int64x2_t ve0_lo = vld1q_s64(a0), ve0_hi = vld1q_s64(a0 + 2);
    int64x2_t ve1_lo = vld1q_s64(a1), ve1_hi = vld1q_s64(a1 + 2);
    int64x2_t ve2_lo = vld1q_s64(a2), ve2_hi = vld1q_s64(a2 + 2);
    for (; k + 4 <= count; k += 4) {
      float64x2_t num_lo =
          vfmaq_f64(vfmaq_f64(vmulq_f64(vcvtq_f64_s64(ve1_lo), vz1),
                              vcvtq_f64_s64(ve0_lo), vz0),
                    vcvtq_f64_s64(ve2_lo), vz2);
      float64x2_t num_hi =
          vfmaq_f64(vfmaq_f64(vmulq_f64(vcvtq_f64_s64(ve1_hi), vz1),
                              vcvtq_f64_s64(ve0_hi), vz0),
                    vcvtq_f64_s64(ve2_hi), vz2);
      float32x4_t depth4 =
          vcvt_high_f32_f64(vcvt_f32_f64(vdivq_f64(num_lo, varea)),
                            vdivq_f64(num_hi, varea));
      float32x4_t cur_d = vld1q_f32(drow + k);
      uint32x4_t mask = vcltq_f32(depth4, cur_d);
      if (vmaxvq_u32(mask)) {
        vst1q_f32(drow + k, vbslq_f32(mask, depth4, cur_d));
        int32x4_t cur_w = vld1q_s32(wrow + k);
        vst1q_s32(wrow + k, vbslq_s32(mask, vslot, cur_w));
      }
      ve0_lo = vaddq_s64(ve0_lo, vstep0);
      ve0_hi = vaddq_s64(ve0_hi, vstep0);
      ve1_lo = vaddq_s64(ve1_lo, vstep1);
      ve1_hi = vaddq_s64(ve1_hi, vstep1);
      ve2_lo = vaddq_s64(ve2_lo, vstep2);
      ve2_hi = vaddq_s64(ve2_hi, vstep2);
    }
    e0 = vgetq_lane_s64(ve0_lo, 0);
    e1 = vgetq_lane_s64(ve1_lo, 0);
    e2 = vgetq_lane_s64(ve2_lo, 0);
  }
#endif
  for (; k < count; ++k) {
    const float depth = float((e0 * z[0] + e1 * z[1] + e2 * z[2]) / area_d);
    if (depth < drow[k]) {
      drow[k] = depth;
      wrow[k] = slot_i;
    }
    e0 += dx[0];
    e1 += dx[1];
    e2 += dx[2];
  }
}

static inline void raster_depth_span(int64_t e0, int64_t e1, int64_t e2,
                                     const int32_t dx[3], const double z[3],
                                     double area_d, float *drow, int count) {
  int k = 0;
#if defined(__aarch64__)
  if (count >= 4) {
    const int64_t dx0 = dx[0], dx1 = dx[1], dx2 = dx[2];
    const float64x2_t vz0 = vdupq_n_f64(z[0]);
    const float64x2_t vz1 = vdupq_n_f64(z[1]);
    const float64x2_t vz2 = vdupq_n_f64(z[2]);
    const float64x2_t varea = vdupq_n_f64(area_d);
    const int64x2_t vstep0 = vdupq_n_s64(dx0 * 4);
    const int64x2_t vstep1 = vdupq_n_s64(dx1 * 4);
    const int64x2_t vstep2 = vdupq_n_s64(dx2 * 4);
    const int64_t a0[4] = {e0, e0 + dx0, e0 + dx0 * 2, e0 + dx0 * 3};
    const int64_t a1[4] = {e1, e1 + dx1, e1 + dx1 * 2, e1 + dx1 * 3};
    const int64_t a2[4] = {e2, e2 + dx2, e2 + dx2 * 2, e2 + dx2 * 3};
    int64x2_t ve0_lo = vld1q_s64(a0), ve0_hi = vld1q_s64(a0 + 2);
    int64x2_t ve1_lo = vld1q_s64(a1), ve1_hi = vld1q_s64(a1 + 2);
    int64x2_t ve2_lo = vld1q_s64(a2), ve2_hi = vld1q_s64(a2 + 2);
    for (; k + 4 <= count; k += 4) {
      float64x2_t num_lo =
          vfmaq_f64(vfmaq_f64(vmulq_f64(vcvtq_f64_s64(ve1_lo), vz1),
                              vcvtq_f64_s64(ve0_lo), vz0),
                    vcvtq_f64_s64(ve2_lo), vz2);
      float64x2_t num_hi =
          vfmaq_f64(vfmaq_f64(vmulq_f64(vcvtq_f64_s64(ve1_hi), vz1),
                              vcvtq_f64_s64(ve0_hi), vz0),
                    vcvtq_f64_s64(ve2_hi), vz2);
      float32x4_t depth4 =
          vcvt_high_f32_f64(vcvt_f32_f64(vdivq_f64(num_lo, varea)),
                            vdivq_f64(num_hi, varea));
      float32x4_t cur_d = vld1q_f32(drow + k);
      uint32x4_t mask = vcltq_f32(depth4, cur_d);
      if (vmaxvq_u32(mask))
        vst1q_f32(drow + k, vbslq_f32(mask, depth4, cur_d));
      ve0_lo = vaddq_s64(ve0_lo, vstep0);
      ve0_hi = vaddq_s64(ve0_hi, vstep0);
      ve1_lo = vaddq_s64(ve1_lo, vstep1);
      ve1_hi = vaddq_s64(ve1_hi, vstep1);
      ve2_lo = vaddq_s64(ve2_lo, vstep2);
      ve2_hi = vaddq_s64(ve2_hi, vstep2);
    }
    e0 = vgetq_lane_s64(ve0_lo, 0);
    e1 = vgetq_lane_s64(ve1_lo, 0);
    e2 = vgetq_lane_s64(ve2_lo, 0);
  }
#endif
  for (; k < count; ++k) {
    const float depth = float((e0 * z[0] + e1 * z[1] + e2 * z[2]) / area_d);
    if (depth < drow[k])
      drow[k] = depth;
    e0 += dx[0];
    e1 += dx[1];
    e2 += dx[2];
  }
}

// ============================================================================
// Deferred Tile Shading Pass 1: 深度＋勝者三角形インデックスのみ超高速描画
// ============================================================================
static inline void raster_tri_prepass_tile(const SetupTri &tri,
                                           uint32_t tri_slot,
                                           const Vertex *verts,
                                           const Material &mat,
                                           float *tile_depth,
                                           int32_t *tile_winner, int tx0,
                                           int ty0, int tile_w, int tx1,
                                           int ty1, float uv_time = 0.f) {
  const int x0 = std::max(int(tri.xmin), tx0);
  const int x1 = std::min(int(tri.xmax), tx1 - 1);
  const int y0 = std::max(int(tri.ymin), ty0);
  const int y1 = std::min(int(tri.ymax), ty1 - 1);
  if (x0 > x1 || y0 > y1)
    return;

  const Point p0{tri.px[0], tri.py[0]};
  const Point p1{tri.px[1], tri.py[1]};
  const Point p2{tri.px[2], tri.py[2]};
  const Point start_pt{int64_t(x0) * subpixel + subpixel / 2,
                       int64_t(y0) * subpixel + subpixel / 2};
  int64_t e_row[3] = {edge(p1, p2, start_pt), edge(p2, p0, start_pt),
                      edge(p0, p1, start_pt)};
  const int span_w = x1 - x0;
  const double area_d = double(tri.area);
  const bool no_mask = (mat.cutoff <= 0.f);
  const int32_t slot_i = int32_t(tri_slot);

  if (no_mask) {
    for (int y = y0; y <= y1; ++y) {
      int klo, khi;
      if (scanline_span(e_row, tri.dx, tri.bias, span_w, klo, khi)) {
        int64_t e0 = e_row[0] + int64_t(klo) * tri.dx[0];
        int64_t e1 = e_row[1] + int64_t(klo) * tri.dx[1];
        int64_t e2 = e_row[2] + int64_t(klo) * tri.dx[2];
        const int off = (y - ty0) * tile_w + (x0 + klo - tx0);
        float *drow = tile_depth + off;
        int32_t *wrow = tile_winner + off;
        const int count = khi - klo + 1;
        raster_prepass_span(e0, e1, e2, tri.dx, tri.z, area_d, drow, wrow,
                            slot_i, count);
      }
      e_row[0] += tri.dy[0];
      e_row[1] += tri.dy[1];
      e_row[2] += tri.dy[2];
    }
    return;
  }

  // MASK あり: alpha テストを通ったときのみ勝者更新
  MipScope mip(mat.mipmapped, tri, verts);
  const Vertex &v0 = verts[tri.vidx[0]];
  const Vertex &v1 = verts[tri.vidx[1]];
  const Vertex &v2 = verts[tri.vidx[2]];
  const bool has_base_tex = (mat.base.pixels != nullptr);
  for (int y = y0; y <= y1; ++y) {
    int klo, khi;
    if (scanline_span(e_row, tri.dx, tri.bias, span_w, klo, khi)) {
      int64_t e0 = e_row[0] + int64_t(klo) * tri.dx[0];
      int64_t e1 = e_row[1] + int64_t(klo) * tri.dx[1];
      int64_t e2 = e_row[2] + int64_t(klo) * tri.dx[2];
      const int off = (y - ty0) * tile_w + (x0 + klo - tx0);
      float *drow = tile_depth + off;
      int32_t *wrow = tile_winner + off;
      const int count = khi - klo + 1;
      for (int k = 0; k < count; ++k) {
        const float depth =
            float((e0 * tri.z[0] + e1 * tri.z[1] + e2 * tri.z[2]) / area_d);
        if (depth < drow[k]) {
          const double denom = e0 * tri.rw[0] + e1 * tri.rw[1] + e2 * tri.rw[2];
          const float w0 = float(e0 * tri.rw[0] / denom);
          const float w1 = float(e1 * tri.rw[1] / denom);
          const float w2 = float(e2 * tri.rw[2] / denom);
          float base_a = 1.f;
          if (has_base_tex) {
            float u = 0.f, v = 0.f;
            u += w0 * v0.uv[0]; u += w1 * v1.uv[0]; u += w2 * v2.uv[0];
            v += w0 * v0.uv[1]; v += w1 * v1.uv[1]; v += w2 * v2.uv[1];
            base_a = mat.mode >= 3 ? mtoon_base_alpha(mat, uv_time, u, v, mat.has_face_uv ? int(v0.color[3]) : 0)
                                   : sample_alpha(mat.base, u, v);
          }
          float col_a = 0.f;
          col_a += w0 * v0.color[3]; col_a += w1 * v1.color[3]; col_a += w2 * v2.color[3];
          if (mat.mode >= 3)
            col_a = 1.f;
          const float alpha =
              std::clamp(base_a * mat.base_factor[3] * col_a, 0.f, 1.f);
          if (alpha >= mat.cutoff) {
            drow[k] = depth;
            wrow[k] = slot_i;
          }
        }
        e0 += tri.dx[0];
        e1 += tri.dx[1];
        e2 += tri.dx[2];
      }
    }
    e_row[0] += tri.dy[0];
    e_row[1] += tri.dy[1];
    e_row[2] += tri.dy[2];
  }
}

// ============================================================================
// Deferred Tile Shading Pass 2: 最終勝者1ピクセルだけをシェーディング（+任意でray共有）
// ============================================================================
static inline void
shade_pbr(const Material &mat, const Target &dst, int x, int y, float depth,
          const SetupTri &tri, float w0, float w1, float w2, float u, float v,
          const Color &base, const float cols[3], const Color &emit, pbr::V n,
          float vis, const Vec3 &shaft, const LightTile *lights, float out[3]) {
  const ToonFrame &frame = *dst.toon;
  const double nx = 2. * (x + .5) / dst.width - 1,
               ny = 1 - 2. * (y + .5) / dst.height;
  const double *m = frame.inv_mvp;
  const double iw = 1. / (m[12] * nx + m[13] * ny + m[14] * depth + m[15]);
  pbr::V p{}, view{}, albedo{};
  for (int c = 0; c < 3; ++c) {
    p[c] = (m[4 * c] * nx + m[4 * c + 1] * ny + m[4 * c + 2] * depth +
            m[4 * c + 3]) *
           iw;
    view[c] = frame.ortho ? frame.view[6 + c] : frame.eye[c] - p[c];
    albedo[c] = base[c] * cols[c] * mat.base_factor[c];
  }
  double toksvig_nlen = 1.0;
  if (mat.normal.pixels) {
    float normal[3] = {float(n[0]), float(n[1]), float(n[2])};
    ToonSurface surf{};
    surf.input = surf.common = {u, v};
    if (mat.mipmapped && frame.tanframes &&
        frame.batches[tri.batch_idx].tangent) {
      ToonUV nuv = surf.uv(mat, mat.normal);
      const Color m = sample_linear(mat.normal, nuv.u, nuv.v);
      const double mx = (m[0] * 2.0 - 1.0) * mat.normal_scale;
      const double my = (m[1] * 2.0 - 1.0) * mat.normal_scale;
      const double mz = m[2] * 2.0 - 1.0;
      toksvig_nlen = std::sqrt(mx * mx + my * my + mz * mz);
    }
    apply_normal_map(tri, mat, frame, w0, w1, w2, surf, tri.front ? 1.f : -1.f,
                     normal);
    n = {normal[0], normal[1], normal[2]};
  }
  float ao = mat.occlusion.pixels
                 ? 1.f + mat.occlusion_strength *
                             (sample_linear(mat.occlusion, u, v)[0] - 1.f)
                 : 1.f;
  if (dst.ao_capsules && dst.num_ao_capsules > 0 && dst.ao_strength > 0.f &&
      mat.ao_receive > 0.f) {
    ao *= eval_capsule_ao_factor(dst.ao_capsules, dst.num_ao_capsules,
                                 dst.ao_strength, mat.ao_receive, p.data(),
                                 n.data());
  }
  const Color mr = mat.metal_rough.pixels ? sample_linear(mat.metal_rough, u, v)
                                          : Color{1, 1, 1, 1};
  const double rough_eff =
      toksvig_nlen < 0.9999
          ? pbr::toksvig_roughness(mat.roughness * mr[1], toksvig_nlen)
          : double(mat.roughness * mr[1]);
  pbr::Surface surface(n, pbr::unit(view), albedo, mat.metallic * mr[2],
                       v4::roughness(tri,rough_eff,frame.spec_aa), frame.environment);
  for (int c = 0; c < 3; ++c)
    out[c] =
        float(albedo[c] * (1 - surface.metal) * (ao * dst.ambient + shaft[c]) +
              emit[c] * mat.emission_factor[c]);
  surface.direct({dst.light[0], dst.light[1], dst.light[2]}, dst.light_color,
                 dst.diffuse * vis, out);
  if (mat.lightmap) {
    pbr::V diffuse{};
    for (int c=0;c<3;++c) diffuse[c]=albedo[c]*ao*(1.-surface.metal);
    v4::baked(*mat.lightmap,p,n,diffuse,out);
  }
  if (frame.environment && frame.environment->sh)
    pbr::environmental(surface, *frame.environment,
                       frame.environment_strength * ao, out, &p);
  if (lights) {
    float add[3];
    accumulate_lights(*lights, p.data(), n.data(), false, 0, 1, add, nullptr,
                      &surface);
    for (int c = 0; c < 3; ++c)
      out[c] += add[c];
  }
}

static void capture_surface(const SceneRenderParams &P, const SetupTri &tri,
                            const Vertex *verts, const Target &dst, int x, int y) {
  const int center = (P.ss - 1) / 2;
  if (x % P.ss != center || y % P.ss != center) return;
  const auto &batch = P.batches[tri.batch_idx];
  const auto &mat = *batch.mat;
  MipScope mip(mat.mipmapped, tri, verts);
  const Point p{int64_t(x)*subpixel + subpixel/2, int64_t(y)*subpixel + subpixel/2};
  const Point a{tri.px[0],tri.py[0]}, b{tri.px[1],tri.py[1]}, c{tri.px[2],tri.py[2]};
  const double e[] = {edge(b,c,p)*tri.rw[0], edge(c,a,p)*tri.rw[1], edge(a,b,p)*tri.rw[2]};
  const double sum = e[0]+e[1]+e[2];
  const float w[] = {float(e[0]/sum),float(e[1]/sum),float(e[2]/sum)};
  auto &pixel = P.aov[(y/P.ss)*P.out_width+x/P.ss];
  pixel.batch = tri.batch_idx+1;
  pixel.depth = float(tri.area/sum);
  const auto &v0=verts[tri.vidx[0]], &v1=verts[tri.vidx[1]], &v2=verts[tri.vidx[2]];
  float u=0, v=0, n[3]{}, color[3]{};
  for(int i=0;i<3;++i) {
    const auto &vertex=verts[tri.vidx[i]];
    u+=w[i]*vertex.uv[0]; v+=w[i]*vertex.uv[1];
    for(int k=0;k<3;++k) { n[k]+=w[i]*vertex.normal[k]; color[k]+=w[i]*vertex.color[k]; }
  }
  const float face = (tri.front || mat.mode==4) ? 1.f : -1.f;
  const float scale = face/std::max(1e-9f,std::sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]));
  for(int k=0;k<3;++k) n[k]*=scale;
  if (mat.mode == -1 || mat.mode == 5) {
    // モーション用のアルファ判定は深度パスで完了。頂点色に入れた隣接時刻の位置を返す。
    std::copy_n(n, 3, pixel.normal);
    std::copy_n(color, 3, pixel.albedo);
    return;
  }
  ToonSurface surf{};
  if(mat.mode>=3) surf=mtoon_surface(mat,batch.uv_time,v0,v1,v2,w[0],w[1],w[2]);
  else {
    surf.input=surf.common={u,v};
    surf.base=mat.base.pixels ? sample(mat.base,u,v) : Color{1,1,1,1};
  }
  if(dst.toon && mat.normal.pixels && (mat.mode==3 || mat.pbr))
    apply_normal_map(tri,mat,*dst.toon,w[0],w[1],w[2],surf,face,n);
  for(int k=0;k<3;++k) {
    pixel.normal[k]=n[k];
    pixel.albedo[k]=mat.mode==4 ? mat.outline_color[k] :
        surf.base[k]*mat.base_factor[k]*(mat.mode==3 ? 1.f : color[k]);
  }
  if (P.diffuse_albedo) {
    float gain = mat.mode == 1 ? 0.f : 1.f;
    if (mat.pbr) {
      const float metal = mat.metal_rough.pixels ? sample_linear(mat.metal_rough, u, v)[2] : 1.f;
      gain *= 1.f - std::clamp(mat.metallic * metal, 0.f, 1.f);
    }
    for (float &value : pixel.albedo) value *= gain;
  }
}

static inline void shade_winner_pixel_edges(
    const SetupTri &tri, const Vertex *verts, const Material &mat,
    const Target &dst, int x, int y, float depth, int64_t e0, int64_t e1,
    int64_t e2, uint32_t tile_surface_mask, const Vec3 *precomputed_ray,
    float out_rgb[3], LightSample *receiver = nullptr,
    const LightTile *lights = nullptr) {
  MipScope mip(mat.mipmapped, tri, verts);
  if (receiver)
    receiver->lit = false;
  if (tri.probe) {
    const float pv = (tri.probe == 2) ? 1.f : 0.f;
    out_rgb[0] = out_rgb[1] = out_rgb[2] = pv;
    return;
  }

  const double denom = e0 * tri.rw[0] + e1 * tri.rw[1] + e2 * tri.rw[2];
  const float w0 = float(e0 * tri.rw[0] / denom);
  const float w1 = float(e1 * tri.rw[1] / denom);
  const float w2 = float(e2 * tri.rw[2] / denom);

  const Vertex &v0 = verts[tri.vidx[0]];
  const Vertex &v1 = verts[tri.vidx[1]];
  const Vertex &v2 = verts[tri.vidx[2]];

  if (mat.mode >= 3 && dst.toon) {
    const ToonSurface surf =
        mtoon_surface(mat, dst.toon->batches[tri.batch_idx].uv_time, v0, v1, v2,
                      w0, w1, w2);
    shade_mtoon(tri, verts, mat, dst, x, y, depth, w0, w1, w2, surf,
                tile_surface_mask, precomputed_ray, out_rgb, receiver, lights);
    return;
  }

  const bool needs_emission = mat.emission_factor[0] != 0.f ||
                              mat.emission_factor[1] != 0.f ||
                              mat.emission_factor[2] != 0.f;
  const bool has_base_tex = (mat.base.pixels != nullptr);
  const bool has_emit_tex = needs_emission && (mat.emission.pixels != nullptr);
  const bool has_shade_tex = (mat.mode == 2) && (mat.shade.pixels != nullptr);
  const bool needs_uv = has_base_tex || has_emit_tex || has_shade_tex ||
                        mat.metal_rough.pixels || mat.normal.pixels ||
                        mat.occlusion.pixels;

  float uv0 = 0.f, uv1 = 0.f;
  if (needs_uv) {
    uv0 += w0 * v0.uv[0]; uv0 += w1 * v1.uv[0]; uv0 += w2 * v2.uv[0];
    uv1 += w0 * v0.uv[1]; uv1 += w1 * v1.uv[1]; uv1 += w2 * v2.uv[1];
  }

  const Color base =
      has_base_tex ? sample(mat.base, uv0, uv1) : Color{1.f, 1.f, 1.f, 1.f};
  float c0 = 0.f, c1 = 0.f, c2 = 0.f;
  c0 += w0 * v0.color[0]; c0 += w1 * v1.color[0]; c0 += w2 * v2.color[0];
  c1 += w0 * v0.color[1]; c1 += w1 * v1.color[1]; c1 += w2 * v2.color[1];
  c2 += w0 * v0.color[2]; c2 += w1 * v1.color[2]; c2 += w2 * v2.color[2];

  const Color emit = needs_emission
                         ? (has_emit_tex ? sample(mat.emission, uv0, uv1)
                                         : Color{1.f, 1.f, 1.f, 1.f})
                         : Color{0.f, 0.f, 0.f, 0.f};

  if (mat.mode == 1) {
    out_rgb[0] = base[0] * c0 * mat.base_factor[0] +
                 mat.emission_factor[0] * emit[0];
    out_rgb[1] = base[1] * c1 * mat.base_factor[1] +
                 mat.emission_factor[1] * emit[1];
    out_rgb[2] = base[2] * c2 * mat.base_factor[2] +
                 mat.emission_factor[2] * emit[2];
    return;
  }

  float n0 = 0.f, n1 = 0.f, n2 = 0.f;
  n0 += w0 * v0.normal[0]; n0 += w1 * v1.normal[0]; n0 += w2 * v2.normal[0];
  n1 += w0 * v0.normal[1]; n1 += w1 * v1.normal[1]; n1 += w2 * v2.normal[1];
  n2 += w0 * v0.normal[2]; n2 += w1 * v1.normal[2]; n2 += w2 * v2.normal[2];
  const float len = std::max(1e-9f, std::sqrt(n0 * n0 + n1 * n1 + n2 * n2));
  const float front_sign = tri.front ? 1.f : -1.f;
  const float light =
      (dst.light[0] * n0 + dst.light[1] * n1 + dst.light[2] * n2) / len *
      front_sign;
  const float vis = dst.shadow ? visibility(dst, x, y, depth) : 1.f;

  const bool do_surface_shaft = dst.fog && (tile_surface_mask != 0);
  Vec3 extra{0.0, 0.0, 0.0};
  if (do_surface_shaft) {
    const Vec3 ray = precomputed_ray
                         ? *precomputed_ray
                         : view_ray(*dst.fog, x, y, dst.width, dst.height);
    const Vec3 point =
        advance(dst.fog->eye, ray, 1.0 / inverse_distance(*dst.fog, depth));
    const double inv_len = (tri.front ? 1.0 : -1.0) / len;
    extra = shaft_lighting_masked(
        *dst.fog, point, {n0 * inv_len, n1 * inv_len, n2 * inv_len},
        tile_surface_mask);
  }

  const float cols[3] = {c0, c1, c2};
  if (mat.pbr && dst.toon) {
    const float inv = front_sign / len;
    shade_pbr(mat, dst, x, y, depth, tri, w0, w1, w2, uv0, uv1, base, cols,
              emit, {n0 * inv, n1 * inv, n2 * inv}, vis, extra, lights,
              out_rgb);
    return;
  }
  if (receiver) {
    // 追加ライトはタイル側でまとめて足す。面の色と表向きの単位法線だけ残す。
    const float inv_len = front_sign / len;
    receiver->lit = true;
    receiver->normal[0] = n0 * inv_len;
    receiver->normal[1] = n1 * inv_len;
    receiver->normal[2] = n2 * inv_len;
    for (int ch = 0; ch < 3; ++ch)
      receiver->albedo[ch] = base[ch] * cols[ch] * mat.base_factor[ch];
  }
  float cap_ao = 1.f;
  if (dst.ao_capsules && dst.num_ao_capsules > 0 && dst.ao_strength > 0.f &&
      mat.ao_receive > 0.f && dst.toon) {
    const double nx_ndc = 2.0 * (x + 0.5) / dst.width - 1.0;
    const double ny_ndc = 1.0 - 2.0 * (y + 0.5) / dst.height;
    const double *m_inv = dst.toon->inv_mvp;
    const double hw =
        m_inv[12] * nx_ndc + m_inv[13] * ny_ndc + m_inv[14] * depth + m_inv[15];
    if (std::abs(hw) > 1e-12) {
      const double wp[3] = {
          (m_inv[0] * nx_ndc + m_inv[1] * ny_ndc + m_inv[2] * depth + m_inv[3]) / hw,
          (m_inv[4] * nx_ndc + m_inv[5] * ny_ndc + m_inv[6] * depth + m_inv[7]) / hw,
          (m_inv[8] * nx_ndc + m_inv[9] * ny_ndc + m_inv[10] * depth + m_inv[11]) / hw};
      const double inv_len = double(front_sign) / double(len);
      const double dn[3] = {n0 * inv_len, n1 * inv_len, n2 * inv_len};
      cap_ao = eval_capsule_ao_factor(dst.ao_capsules, dst.num_ao_capsules,
                                      dst.ao_strength, mat.ao_receive, wp, dn);
    }
  }
  if (mat.mode == 0) {
    const float ndl = std::max(0.f, light);
    for (int ch = 0; ch < 3; ++ch) {
      const float lit = base[ch] * cols[ch] * mat.base_factor[ch];
      float rgb = lit * (dst.ambient * cap_ao +
                         dst.diffuse * dst.light_color[ch] * vis * ndl);
      rgb += mat.emission_factor[ch] * emit[ch];
      out_rgb[ch] = do_surface_shaft ? rgb + float(lit * extra[ch]) : rgb;
    }
    if (mat.lightmap && dst.toon) {
      float point[3];
      face_point(*dst.toon,dst,x,y,depth,point);
      const double inv=front_sign/len;
      pbr::V albedo{};
      for (int c=0;c<3;++c) albedo[c]=base[c]*cols[c]*mat.base_factor[c]*cap_ao;
      v4::baked(*mat.lightmap,v4::vec(point),{n0*inv,n1*inv,n2*inv},albedo,out_rgb);
    }
  } else { // mat.mode == 2 (MToon)
    const Color shade = has_shade_tex ? sample(mat.shade, uv0, uv1)
                                      : Color{1.f, 1.f, 1.f, 1.f};
    const float toony_denom = std::max(.0001f, 1.f - mat.toony);
    const float ramp =
        std::clamp(.5f + .5f * (light + mat.shift) / toony_denom, 0.f, 1.f);
    for (int ch = 0; ch < 3; ++ch) {
      const float lit = base[ch] * cols[ch] * mat.base_factor[ch];
      float rgb = .32f * ((dst.ambient * cap_ao) / .45f) * lit +
                  .68f * (dst.diffuse / .55f) * dst.light_color[ch] *
                      ((1.f - ramp * vis) * shade[ch] * mat.shade_factor[ch] +
                       ramp * vis * lit);
      rgb += mat.emission_factor[ch] * emit[ch];
      out_rgb[ch] = do_surface_shaft ? rgb + float(lit * extra[ch]) : rgb;
    }
  }
}

static inline void shade_winner_pixel(
    const SetupTri &tri, const Vertex *verts, const Material &mat,
    const Target &dst, int x, int y, float depth, uint32_t tile_surface_mask,
    const Vec3 *precomputed_ray, float out_rgb[3],
    LightSample *receiver = nullptr, const LightTile *lights = nullptr) {
  const Point p0{tri.px[0], tri.py[0]};
  const Point p1{tri.px[1], tri.py[1]};
  const Point p2{tri.px[2], tri.py[2]};
  const Point center{int64_t(x) * subpixel + subpixel / 2,
                     int64_t(y) * subpixel + subpixel / 2};
  shade_winner_pixel_edges(tri, verts, mat, dst, x, y, depth,
                           edge(p1, p2, center), edge(p2, p0, center),
                           edge(p0, p1, center), tile_surface_mask,
                           precomputed_ray, out_rgb, receiver, lights);
}

// 追加ライトをタイル内の不透明面へ足す。出力画素（ss×ss サンプル）が同じ三角形で
// 埋まっていれば、画素中心の位置と平均法線で一度だけ評価して全サンプルに配る。
// 三角形の境界をまたぐ画素はサンプルごとに評価する。
static inline void add_tile_lights(const LightTile &lights,
                                   const SetupTri *tris,
                                   const BatchDesc *batches,
                                   const int32_t *tile_winner,
                                   const float *tile_depth,
                                   const LightSample *samples, float *tile_rgb,
                                   int tx0, int ty0, int tw, int th, int ss) {
  const PreparedLights &set = *lights.lights;
  const int per_pixel = ss * ss;
  for (int by = 0; by < th; by += ss) {
    for (int bx = 0; bx < tw; bx += ss) {
      const int first = by * tw + bx;
      const int32_t slot = tile_winner[first];
      bool uniform = slot >= 0;
      for (int sy = 0; sy < ss && uniform; ++sy)
        for (int sx = 0; sx < ss; ++sx)
          uniform &= tile_winner[first + sy * tw + sx] == slot;
      if (uniform && samples[first].lit && batches[tris[slot].batch_idx].mat->mode == 3)
        for (int sy = 0; sy < ss && uniform; ++sy)
          for (int sx = 0; sx < ss; ++sx)
            uniform &= samples[first + sy * tw + sx].shift == samples[first].shift;
      if (uniform) {
        if (!samples[first].lit)
          continue;
        const Material &mat = *batches[tris[slot].batch_idx].mat;
        double depth = 0.0, normal[3] = {0.0, 0.0, 0.0};
        for (int sy = 0; sy < ss; ++sy)
          for (int sx = 0; sx < ss; ++sx) {
            const int i = first + sy * tw + sx;
            depth += tile_depth[i];
            for (int a = 0; a < 3; ++a)
              normal[a] += samples[i].normal[a];
          }
        const double norm = std::sqrt(normal[0] * normal[0] +
                                      normal[1] * normal[1] +
                                      normal[2] * normal[2]);
        if (!(norm > 0.0))
          continue;
        for (int a = 0; a < 3; ++a)
          normal[a] /= norm;
        double world[3];
        set.unproject((tx0 + bx + 0.5 * ss) * set.step_x - 1.0,
                      1.0 - (ty0 + by + 0.5 * ss) * set.step_y,
                      depth / per_pixel, world);
        float added[3], shadow[3];
        const bool full = mat.mode == 3;
        accumulate_lights(lights, world, normal, mat.mode >= 2, full ? samples[first].shift : mat.shift,
                          std::max(.0001f, 1.f - mat.toony), added, full ? shadow : nullptr);
        for (int sy = 0; sy < ss; ++sy)
          for (int sx = 0; sx < ss; ++sx) {
            const int i = first + sy * tw + sx;
            for (int ch = 0; ch < 3; ++ch)
              tile_rgb[3 * i + ch] += samples[i].albedo[ch] * added[ch] + (full ? samples[i].shade[ch] * shadow[ch] : 0.f);
          }
        continue;
      }
      for (int sy = 0; sy < ss; ++sy)
        for (int sx = 0; sx < ss; ++sx) {
          const int i = first + sy * tw + sx;
          const int32_t own = tile_winner[i];
          if (own < 0 || !samples[i].lit)
            continue;
          const Material &mat = *batches[tris[own].batch_idx].mat;
          const double normal[3] = {samples[i].normal[0], samples[i].normal[1],
                                    samples[i].normal[2]};
          double world[3];
          set.world(tx0 + bx + sx, ty0 + by + sy, tile_depth[i], world);
          float added[3], shadow[3];
          const bool full = mat.mode == 3;
          accumulate_lights(lights, world, normal, mat.mode >= 2, full ? samples[i].shift : mat.shift,
                            std::max(.0001f, 1.f - mat.toony), added, full ? shadow : nullptr);
          for (int ch = 0; ch < 3; ++ch)
            tile_rgb[3 * i + ch] += samples[i].albedo[ch] * added[ch] + (full ? samples[i].shade[ch] * shadow[ch] : 0.f);
        }
    }
  }
}

// 既存 draw() の DepthOnly 互換ラスタライズ
static void raster_tri_depth_tile(const SetupTri &tri, const Vertex *verts,
                                  const Material &mat, float *tile_depth,
                                  int tx0, int ty0, int tile_w, int tx1,
                                  int ty1) {
  MipScope mip(mat.mipmapped, tri, verts);
  const int x0 = std::max(int(tri.xmin), tx0);
  const int x1 = std::min(int(tri.xmax), tx1 - 1);
  const int y0 = std::max(int(tri.ymin), ty0);
  const int y1 = std::min(int(tri.ymax), ty1 - 1);
  if (x0 > x1 || y0 > y1)
    return;

  const Point p0{tri.px[0], tri.py[0]};
  const Point p1{tri.px[1], tri.py[1]};
  const Point p2{tri.px[2], tri.py[2]};
  const Point start_pt{int64_t(x0) * subpixel + subpixel / 2,
                       int64_t(y0) * subpixel + subpixel / 2};
  int64_t e_row[3] = {edge(p1, p2, start_pt), edge(p2, p0, start_pt),
                      edge(p0, p1, start_pt)};
  const int span_w = x1 - x0;
  const double area_d = double(tri.area);
  const bool no_mask = (mat.cutoff <= 0.f);

  if (no_mask) {
    for (int y = y0; y <= y1; ++y) {
      int klo, khi;
      if (scanline_span(e_row, tri.dx, tri.bias, span_w, klo, khi)) {
        int64_t e0 = e_row[0] + int64_t(klo) * tri.dx[0];
        int64_t e1 = e_row[1] + int64_t(klo) * tri.dx[1];
        int64_t e2 = e_row[2] + int64_t(klo) * tri.dx[2];
        float *drow = tile_depth + (y - ty0) * tile_w + (x0 + klo - tx0);
        const int count = khi - klo + 1;
        raster_depth_span(e0, e1, e2, tri.dx, tri.z, area_d, drow, count);
      }
      e_row[0] += tri.dy[0];
      e_row[1] += tri.dy[1];
      e_row[2] += tri.dy[2];
    }
    return;
  }

  const Vertex &v0 = verts[tri.vidx[0]];
  const Vertex &v1 = verts[tri.vidx[1]];
  const Vertex &v2 = verts[tri.vidx[2]];
  const bool has_base_tex = (mat.base.pixels != nullptr);
  for (int y = y0; y <= y1; ++y) {
    int klo, khi;
    if (scanline_span(e_row, tri.dx, tri.bias, span_w, klo, khi)) {
      int64_t e0 = e_row[0] + int64_t(klo) * tri.dx[0];
      int64_t e1 = e_row[1] + int64_t(klo) * tri.dx[1];
      int64_t e2 = e_row[2] + int64_t(klo) * tri.dx[2];
      float *drow = tile_depth + (y - ty0) * tile_w + (x0 + klo - tx0);
      const int count = khi - klo + 1;
      for (int k = 0; k < count; ++k) {
        const float depth =
            float((e0 * tri.z[0] + e1 * tri.z[1] + e2 * tri.z[2]) / area_d);
        if (depth < drow[k]) {
          const double denom = e0 * tri.rw[0] + e1 * tri.rw[1] + e2 * tri.rw[2];
          const float w0 = float(e0 * tri.rw[0] / denom);
          const float w1 = float(e1 * tri.rw[1] / denom);
          const float w2 = float(e2 * tri.rw[2] / denom);
          float base_a = 1.f;
          if (has_base_tex) {
            float u = 0.f, v = 0.f;
            u += w0 * v0.uv[0]; u += w1 * v1.uv[0]; u += w2 * v2.uv[0];
            v += w0 * v0.uv[1]; v += w1 * v1.uv[1]; v += w2 * v2.uv[1];
            base_a = mat.mode >= 3 ? mtoon_base_alpha(mat, 0.f, u, v, mat.has_face_uv ? int(v0.color[3]) : 0)
                                   : sample_alpha(mat.base, u, v);
          }
          float col_a = 0.f;
          col_a += w0 * v0.color[3]; col_a += w1 * v1.color[3]; col_a += w2 * v2.color[3];
          if (mat.mode >= 3)
            col_a = 1.f;
          const float alpha =
              std::clamp(base_a * mat.base_factor[3] * col_a, 0.f, 1.f);
          if (alpha >= mat.cutoff)
            drow[k] = depth;
        }
        e0 += tri.dx[0];
        e1 += tri.dx[1];
        e2 += tri.dx[2];
      }
    }
    e_row[0] += tri.dy[0];
    e_row[1] += tri.dy[1];
    e_row[2] += tri.dy[2];
  }
}

// 超スリム DepthSetupTri (96B) 専用ラスタライザ
static inline void raster_depth_setup_tri(const DepthSetupTri &tri,
                                          const DepthMaskInfo *mask_infos,
                                          const BatchDesc *batches,
                                          float *tile_depth, int tx0, int ty0,
                                          int tile_w, int tx1, int ty1) {
  const int x0 = std::max(int(tri.xmin), tx0);
  const int x1 = std::min(int(tri.xmax), tx1 - 1);
  const int y0 = std::max(int(tri.ymin), ty0);
  const int y1 = std::min(int(tri.ymax), ty1 - 1);
  if (x0 > x1 || y0 > y1)
    return;

  const Point p0{tri.px[0], tri.py[0]};
  const Point p1{tri.px[1], tri.py[1]};
  const Point p2{tri.px[2], tri.py[2]};
  const Point start_pt{int64_t(x0) * subpixel + subpixel / 2,
                       int64_t(y0) * subpixel + subpixel / 2};
  int64_t e_row[3] = {edge(p1, p2, start_pt), edge(p2, p0, start_pt),
                      edge(p0, p1, start_pt)};
  const int span_w = x1 - x0;
  const double area_d = double(tri.area);

  if (tri.mask_idx < 0) {
    for (int y = y0; y <= y1; ++y) {
      int klo, khi;
      if (scanline_span(e_row, tri.dx, tri.bias, span_w, klo, khi)) {
        int64_t e0 = e_row[0] + int64_t(klo) * tri.dx[0];
        int64_t e1 = e_row[1] + int64_t(klo) * tri.dx[1];
        int64_t e2 = e_row[2] + int64_t(klo) * tri.dx[2];
        float *drow = tile_depth + (y - ty0) * tile_w + (x0 + klo - tx0);
        const int count = khi - klo + 1;
        raster_depth_span(e0, e1, e2, tri.dx, tri.z, area_d, drow, count);
      }
      e_row[0] += tri.dy[0];
      e_row[1] += tri.dy[1];
      e_row[2] += tri.dy[2];
    }
    return;
  }

  const DepthMaskInfo &mi = mask_infos[tri.mask_idx];
  const Material &mat = *batches[mi.batch_idx].mat;
  MipScope mip(mat.mipmapped, tri, mi);
  const bool has_base_tex = (mat.base.pixels != nullptr);
  for (int y = y0; y <= y1; ++y) {
    int klo, khi;
    if (scanline_span(e_row, tri.dx, tri.bias, span_w, klo, khi)) {
      int64_t e0 = e_row[0] + int64_t(klo) * tri.dx[0];
      int64_t e1 = e_row[1] + int64_t(klo) * tri.dx[1];
      int64_t e2 = e_row[2] + int64_t(klo) * tri.dx[2];
      float *drow = tile_depth + (y - ty0) * tile_w + (x0 + klo - tx0);
      const int count = khi - klo + 1;
      for (int k = 0; k < count; ++k) {
        const float depth =
            float((e0 * tri.z[0] + e1 * tri.z[1] + e2 * tri.z[2]) / area_d);
        if (depth < drow[k]) {
          const double denom = e0 * mi.rw[0] + e1 * mi.rw[1] + e2 * mi.rw[2];
          const float w0 = float(e0 * mi.rw[0] / denom);
          const float w1 = float(e1 * mi.rw[1] / denom);
          const float w2 = float(e2 * mi.rw[2] / denom);
          float base_a = 1.f;
          if (has_base_tex) {
            float u = 0.f, v = 0.f;
            u += w0 * mi.uv[0][0]; u += w1 * mi.uv[1][0]; u += w2 * mi.uv[2][0];
            v += w0 * mi.uv[0][1]; v += w1 * mi.uv[1][1]; v += w2 * mi.uv[2][1];
            base_a = mat.mode >= 3
                         ? mtoon_base_alpha(mat, batches[mi.batch_idx].uv_time, u, v, mat.has_face_uv ? int(mi.alpha[0]) : 0)
                         : sample_alpha(mat.base, u, v);
          }
          float col_a = 0.f;
          col_a += w0 * mi.alpha[0]; col_a += w1 * mi.alpha[1]; col_a += w2 * mi.alpha[2];
          if (mat.mode >= 3)
            col_a = 1.f;
          const float alpha =
              std::clamp(base_a * mat.base_factor[3] * col_a, 0.f, 1.f);
          if (alpha >= mat.cutoff)
            drow[k] = depth;
        }
        e0 += tri.dx[0];
        e1 += tri.dx[1];
        e2 += tri.dx[2];
      }
    }
    e_row[0] += tri.dy[0];
    e_row[1] += tri.dy[1];
    e_row[2] += tri.dy[2];
  }
}

// 合成結果を最前面の露出基準で保持する。仕上げの倍率を掛けると各層が
// 自分の露出になるため、半透明面を何枚重ねても奥の色の露出が変わらない。
struct BlendExposure {
  const float *gain = nullptr;
  int32_t *batch = nullptr; // 不透明パス後の tile_winner を各サンプルのバッチ番号に再利用。

  void over(float *out, const float *layer, float alpha, int i, int id) const {
    float behind = 1.f - alpha;
    if (gain) {
      const float previous = gain[batch[i]];
      if (previous != gain[id]) behind *= previous / gain[id];
      batch[i] = id;
    }
    for (int k = 0; k < 3; ++k)
      out[k] = layer[k] * alpha + out[k] * behind;
  }
};

// MToon 1.0 の半透明面を合成するフォワードラスタライズ
static void raster_tri_color_tile_mtoon(const SetupTri &tri, const Vertex *verts,
                                        const Material &mat, const Target &dst,
                                        float *tile_rgb, float *tile_depth,
                                        int32_t *tile_id, int tx0, int ty0,
                                        int tile_w, int tx1, int ty1,
                                        uint32_t tile_surface_mask,
                                        const PreparedFog *pf,
                                        uint32_t tile_fog_mask, const LightTile *lights,
                                        const SceneRenderParams *capture, BlendExposure exposure) {
  const int x0 = std::max(int(tri.xmin), tx0);
  const int x1 = std::min(int(tri.xmax), tx1 - 1);
  const int y0 = std::max(int(tri.ymin), ty0);
  const int y1 = std::min(int(tri.ymax), ty1 - 1);
  if (x0 > x1 || y0 > y1)
    return;
  const Vertex &v0 = verts[tri.vidx[0]];
  const Vertex &v1 = verts[tri.vidx[1]];
  const Vertex &v2 = verts[tri.vidx[2]];
  const Point p0{tri.px[0], tri.py[0]};
  const Point p1{tri.px[1], tri.py[1]};
  const Point p2{tri.px[2], tri.py[2]};
  const Point start_pt{int64_t(x0) * subpixel + subpixel / 2,
                       int64_t(y0) * subpixel + subpixel / 2};
  int64_t e_row[3] = {edge(p1, p2, start_pt), edge(p2, p0, start_pt),
                      edge(p0, p1, start_pt)};
  const int span_w = x1 - x0;
  const double area_d = double(tri.area);
  const bool is_blend = (mat.cutoff == -2.f);
  const float uv_time = dst.toon->batches[tri.batch_idx].uv_time;

  for (int y = y0; y <= y1; ++y) {
    int klo, khi;
    if (scanline_span(e_row, tri.dx, tri.bias, span_w, klo, khi)) {
      int64_t e0 = e_row[0] + int64_t(klo) * tri.dx[0];
      int64_t e1 = e_row[1] + int64_t(klo) * tri.dx[1];
      int64_t e2 = e_row[2] + int64_t(klo) * tri.dx[2];
      const int offset = (y - ty0) * tile_w + (x0 + klo - tx0);
      const int count = khi - klo + 1;
      for (int k = 0; k < count; ++k) {
        const float depth =
            float((e0 * tri.z[0] + e1 * tri.z[1] + e2 * tri.z[2]) / area_d);
        if (depth < tile_depth[offset + k]) {
          const double denom = e0 * tri.rw[0] + e1 * tri.rw[1] + e2 * tri.rw[2];
          const float w0 = float(e0 * tri.rw[0] / denom);
          const float w1 = float(e1 * tri.rw[1] / denom);
          const float w2 = float(e2 * tri.rw[2] / denom);
          const ToonSurface surf = mtoon_surface(mat, uv_time, v0, v1, v2, w0, w1, w2);
          const float alpha = surf.alpha;
          if (is_blend ? alpha > 0.f : !(alpha < mat.cutoff)) {
            const int x = x0 + klo + k;
            float layer[3];
            if (tri.probe)
              layer[0] = layer[1] = layer[2] = (tri.probe == 2) ? 1.f : 0.f;
            else {
              LightSample receiver{};
              shade_mtoon(tri, verts, mat, dst, x, y, depth, w0, w1, w2, surf,
                          tile_surface_mask, nullptr, layer, lights ? &receiver : nullptr, lights);
              if (lights && receiver.lit) {
                double world[3], normal[3];
                std::copy_n(receiver.normal, 3, normal);
                lights->lights->world(x, y, depth, world);
                float added[3], shadow[3];
                accumulate_lights(*lights, world, normal, true, receiver.shift,
                                  std::max(.0001f, 1.f - mat.toony), added, shadow);
                for (int ch = 0; ch < 3; ++ch)
                  layer[ch] += receiver.albedo[ch] * added[ch] + receiver.shade[ch] * shadow[ch];
              }
            }
            if (dst.fog && is_blend) {
              const Vec3 ray = view_ray(*dst.fog, x, y, dst.width, dst.height);
              if (pf)
                fog_color_prep(*pf, ray, depth, tile_fog_mask, layer);
              else
                fog_color(*dst.fog, ray, depth, layer);
            }
            float *out = tile_rgb + 3 * (offset + k);
            if (is_blend) {
              if (mat.z_write)
                tile_depth[offset + k] = depth;
              exposure.over(out, layer, alpha, offset + k, tri.batch_idx + 1);
            } else {
              out[0] = layer[0];
              out[1] = layer[1];
              out[2] = layer[2];
              tile_depth[offset + k] = depth;
            }
            tile_id[offset + k] = tri.tri_id;
            if (capture) capture_surface(*capture,tri,verts,dst,x,y);
          }
        }
        e0 += tri.dx[0];
        e1 += tri.dx[1];
        e2 += tri.dx[2];
      }
    }
    e_row[0] += tri.dy[0];
    e_row[1] += tri.dy[1];
    e_row[2] += tri.dy[2];
  }
}

// フォワードカラーラスタライズ（半透明 BLEND および既存単発 draw() 用）
static void raster_tri_color_tile(const SetupTri &tri, const Vertex *verts,
                                  const Material &mat, const Target &dst,
                                  float *tile_rgb, float *tile_depth,
                                  int32_t *tile_id, int tx0, int ty0,
                                  int tile_w, int tx1, int ty1,
                                  uint32_t tile_surface_mask,
                                  const PreparedFog *pf = nullptr,
                                  uint32_t tile_fog_mask = 0xFFFFFFFFu,
                                  const LightTile *lights = nullptr,
                                  const SceneRenderParams *capture = nullptr,
                                  BlendExposure exposure = {}) {
  MipScope mip(mat.mipmapped, tri, verts);
  if (mat.mode >= 3 && dst.toon) {
    raster_tri_color_tile_mtoon(tri, verts, mat, dst, tile_rgb, tile_depth,
                                tile_id, tx0, ty0, tile_w, tx1, ty1,
                                tile_surface_mask, pf, tile_fog_mask, lights, capture, exposure);
    return;
  }
  const int x0 = std::max(int(tri.xmin), tx0);
  const int x1 = std::min(int(tri.xmax), tx1 - 1);
  const int y0 = std::max(int(tri.ymin), ty0);
  const int y1 = std::min(int(tri.ymax), ty1 - 1);
  if (x0 > x1 || y0 > y1)
    return;

  const Vertex &v0 = verts[tri.vidx[0]];
  const Vertex &v1 = verts[tri.vidx[1]];
  const Vertex &v2 = verts[tri.vidx[2]];

  const Point p0{tri.px[0], tri.py[0]};
  const Point p1{tri.px[1], tri.py[1]};
  const Point p2{tri.px[2], tri.py[2]};
  const Point start_pt{int64_t(x0) * subpixel + subpixel / 2,
                       int64_t(y0) * subpixel + subpixel / 2};
  int64_t e_row[3] = {edge(p1, p2, start_pt), edge(p2, p0, start_pt),
                      edge(p0, p1, start_pt)};
  const int span_w = x1 - x0;
  const double area_d = double(tri.area);
  const bool is_blend = (mat.cutoff == -2.f);
  const bool has_mask = (mat.cutoff > 0.f) || is_blend;
  const bool needs_emission = mat.emission_factor[0] != 0.f ||
                              mat.emission_factor[1] != 0.f ||
                              mat.emission_factor[2] != 0.f;
  const bool has_base_tex = (mat.base.pixels != nullptr);
  const bool has_emit_tex = needs_emission && (mat.emission.pixels != nullptr);
  const bool has_shade_tex = (mat.mode == 2) && (mat.shade.pixels != nullptr);
  const bool needs_uv = has_base_tex || has_emit_tex || has_shade_tex ||
                        mat.metal_rough.pixels || mat.normal.pixels ||
                        mat.occlusion.pixels;
  const bool is_unlit = (mat.mode == 1);
  const bool do_surface_shaft =
      (!is_unlit) && dst.fog && (tile_surface_mask != 0);
  const bool do_blend_fog = dst.fog && is_blend;
  const bool do_shadow = (!is_unlit) && (dst.shadow != nullptr);
  const float front_sign = tri.front ? 1.f : -1.f;
  const float toony_denom = std::max(.0001f, 1.f - mat.toony);
  const uint8_t probe = tri.probe;

  for (int y = y0; y <= y1; ++y) {
    int klo, khi;
    if (scanline_span(e_row, tri.dx, tri.bias, span_w, klo, khi)) {
      int64_t e0 = e_row[0] + int64_t(klo) * tri.dx[0];
      int64_t e1 = e_row[1] + int64_t(klo) * tri.dx[1];
      int64_t e2 = e_row[2] + int64_t(klo) * tri.dx[2];
      const int ly = y - ty0;
      const int lx0 = x0 + klo - tx0;
      float *drow = tile_depth + ly * tile_w + lx0;
      int32_t *irow = tile_id + ly * tile_w + lx0;
      float *rrow = tile_rgb + (ly * tile_w + lx0) * 3;
      const int count = khi - klo + 1;

      for (int k = 0; k < count; ++k) {
        const float depth =
            float((e0 * tri.z[0] + e1 * tri.z[1] + e2 * tri.z[2]) / area_d);
        if (depth < drow[k]) {
          const double denom = e0 * tri.rw[0] + e1 * tri.rw[1] + e2 * tri.rw[2];
          const float w0 = float(e0 * tri.rw[0] / denom);
          const float w1 = float(e1 * tri.rw[1] / denom);
          const float w2 = float(e2 * tri.rw[2] / denom);

          float uv0 = 0.f, uv1 = 0.f;
          if (needs_uv) {
            uv0 += w0 * v0.uv[0]; uv0 += w1 * v1.uv[0]; uv0 += w2 * v2.uv[0];
            uv1 += w0 * v0.uv[1]; uv1 += w1 * v1.uv[1]; uv1 += w2 * v2.uv[1];
          }

          Color base =
              has_base_tex ? sample(mat.base, uv0, uv1) : Color{1.f, 1.f, 1.f, 1.f};
          float c3 = 0.f;
          c3 += w0 * v0.color[3]; c3 += w1 * v1.color[3]; c3 += w2 * v2.color[3];
          const float alpha =
              std::clamp(base[3] * mat.base_factor[3] * c3, 0.f, 1.f);

          if (!has_mask || !(alpha < mat.cutoff || (is_blend && alpha <= 0.f))) {
            const int x = x0 + klo + k;
            float layer[3];
            if (probe) {
              const float pv = (probe == 2) ? 1.f : 0.f;
              layer[0] = layer[1] = layer[2] = pv;
              if (do_blend_fog) {
                Vec3 ray = view_ray(*dst.fog, x, y, dst.width, dst.height);
                if (pf)
                  fog_color_prep(*pf, ray, depth, tile_fog_mask, layer);
                else
                  fog_color(*dst.fog, ray, depth, layer);
              }
            } else {
              float c0 = 0.f, c1 = 0.f, c2 = 0.f;
              c0 += w0 * v0.color[0]; c0 += w1 * v1.color[0]; c0 += w2 * v2.color[0];
              c1 += w0 * v0.color[1]; c1 += w1 * v1.color[1]; c1 += w2 * v2.color[1];
              c2 += w0 * v0.color[2]; c2 += w1 * v1.color[2]; c2 += w2 * v2.color[2];

              Color emit = needs_emission
                               ? (has_emit_tex ? sample(mat.emission, uv0, uv1)
                                               : Color{1.f, 1.f, 1.f, 1.f})
                               : Color{0.f, 0.f, 0.f, 0.f};

              if (is_unlit) {
                layer[0] = base[0] * c0 * mat.base_factor[0] +
                           mat.emission_factor[0] * emit[0];
                layer[1] = base[1] * c1 * mat.base_factor[1] +
                           mat.emission_factor[1] * emit[1];
                layer[2] = base[2] * c2 * mat.base_factor[2] +
                           mat.emission_factor[2] * emit[2];
                if (do_blend_fog) {
                  Vec3 ray = view_ray(*dst.fog, x, y, dst.width, dst.height);
                  if (pf)
                    fog_color_prep(*pf, ray, depth, tile_fog_mask, layer);
                  else
                    fog_color(*dst.fog, ray, depth, layer);
                }
              } else {
                float n0 = 0.f, n1 = 0.f, n2 = 0.f;
                n0 += w0 * v0.normal[0]; n0 += w1 * v1.normal[0]; n0 += w2 * v2.normal[0];
                n1 += w0 * v0.normal[1]; n1 += w1 * v1.normal[1]; n1 += w2 * v2.normal[1];
                n2 += w0 * v0.normal[2]; n2 += w1 * v1.normal[2]; n2 += w2 * v2.normal[2];
                const float len =
                    std::max(1e-9f, std::sqrt(n0 * n0 + n1 * n1 + n2 * n2));
                const float light =
                    (dst.light[0] * n0 + dst.light[1] * n1 + dst.light[2] * n2) /
                    len * front_sign;
                const float vis = do_shadow ? visibility(dst, x, y, depth) : 1.f;

                Vec3 ray{}, extra{0.0, 0.0, 0.0};
                if (do_surface_shaft || do_blend_fog) {
                  ray = view_ray(*dst.fog, x, y, dst.width, dst.height);
                  if (do_surface_shaft) {
                    const Vec3 point =
                        advance(dst.fog->eye, ray,
                                1.0 / inverse_distance(*dst.fog, depth));
                    const double inv_len = (tri.front ? 1.0 : -1.0) / len;
                    extra = shaft_lighting_masked(
                        *dst.fog, point,
                        {n0 * inv_len, n1 * inv_len, n2 * inv_len},
                        tile_surface_mask);
                  }
                }

                const float cols[3] = {c0, c1, c2};
                float added[3];
                if (lights && !mat.pbr) {
                  double world[3];
                  lights->lights->world(x, y, depth, world);
                  const double inv_len = (tri.front ? 1.0 : -1.0) / len;
                  const double normal[3] = {n0 * inv_len, n1 * inv_len,
                                            n2 * inv_len};
                  accumulate_lights(*lights, world, normal, mat.mode == 2,
                                    mat.shift, toony_denom, added);
                }
                if (mat.pbr && dst.toon) {
                  const float inv = (tri.front ? 1.f : -1.f) / len;
                  shade_pbr(mat, dst, x, y, depth, tri, w0, w1, w2, uv0, uv1,
                            base, cols, emit, {n0 * inv, n1 * inv, n2 * inv},
                            vis, extra, lights, layer);
                } else if (mat.mode == 0) {
                  const float ndl = std::max(0.f, light);
                  for (int ch = 0; ch < 3; ++ch) {
                    const float lit = base[ch] * cols[ch] * mat.base_factor[ch];
                    float rgb = lit * (dst.ambient +
                                       dst.diffuse * dst.light_color[ch] * vis *
                                           ndl);
                    rgb += mat.emission_factor[ch] * emit[ch];
                    layer[ch] =
                        do_surface_shaft ? rgb + float(lit * extra[ch]) : rgb;
                    if (lights)
                      layer[ch] += lit * added[ch];
                  }
                } else {
                  Color shade = has_shade_tex ? sample(mat.shade, uv0, uv1)
                                              : Color{1.f, 1.f, 1.f, 1.f};
                  const float ramp = std::clamp(
                      .5f + .5f * (light + mat.shift) / toony_denom, 0.f, 1.f);
                  for (int ch = 0; ch < 3; ++ch) {
                    const float lit = base[ch] * cols[ch] * mat.base_factor[ch];
                    float rgb =
                        .32f * (dst.ambient / .45f) * lit +
                        .68f * (dst.diffuse / .55f) * dst.light_color[ch] *
                            ((1.f - ramp * vis) * shade[ch] *
                                 mat.shade_factor[ch] +
                             ramp * vis * lit);
                    rgb += mat.emission_factor[ch] * emit[ch];
                    layer[ch] =
                        do_surface_shaft ? rgb + float(lit * extra[ch]) : rgb;
                    if (lights)
                      layer[ch] += lit * added[ch];
                  }
                }
                if (do_blend_fog) {
                  if (pf)
                    fog_color_prep(*pf, ray, depth, tile_fog_mask, layer);
                  else
                    fog_color(*dst.fog, ray, depth, layer);
                }
              }
            }

            float *out = rrow + 3 * k;
            if (is_blend) {
              exposure.over(out, layer, alpha, ly * tile_w + lx0 + k, tri.batch_idx + 1);
            } else {
              out[0] = layer[0];
              out[1] = layer[1];
              out[2] = layer[2];
              drow[k] = depth;
            }
            irow[k] = tri.tri_id;
            if (capture) capture_surface(*capture,tri,verts,dst,x,y);
          }
        }
        e0 += tri.dx[0];
        e1 += tri.dx[1];
        e2 += tri.dx[2];
      }
    }
    e_row[0] += tri.dy[0];
    e_row[1] += tri.dy[1];
    e_row[2] += tri.dy[2];
  }
}

// ============================================================================
// 頂点変換・ビニング用ヘルパ
// ============================================================================
struct TransformBatchChunk {
  int batch_idx;
  int start;
  int end;
  int vert_offset;
};

struct TransformContext {
  const BatchDesc *batches;
  const TransformBatchChunk *chunks;
  const double *mvp;
  Vertex *verts;
  double *clip_w_f64;
  std::atomic<int> *invalid;
  float *tanframes; // 法線マップを使う描画だけ確保する
};

static inline void transform_verts_chunk(const TransformContext &ctx,
                                         size_t idx) {
  const auto &ch = ctx.chunks[idx];
  const BatchDesc &b = ctx.batches[ch.batch_idx];
  const double *m = ctx.mvp;
  const double *pos = b.pos;
  const double *nrm = b.normal;
  const float *uv = b.uv;
  const float *col = b.color;
  Vertex *dst = ctx.verts + ch.vert_offset;
  double *cw = ctx.clip_w_f64 ? (ctx.clip_w_f64 + ch.vert_offset) : nullptr;
  bool bad = false;

  if (ctx.tanframes && needs_tangent_frame(b))
    mtoon_tangent_frames(b, ch.start, ch.end,
                         ctx.tanframes + kTangentStride * size_t(ch.vert_offset));
  if (b.mat->mode == 4) {
    if (mtoon_outline_verts(b, m, ch.start, ch.end, dst, cw))
      ctx.invalid->store(1, std::memory_order_relaxed);
    return;
  }

#if defined(__aarch64__)
  const double m04_a[2] = {m[0], m[4]}, m15_a[2] = {m[1], m[5]};
  const double m26_a[2] = {m[2], m[6]}, m37_a[2] = {m[3], m[7]};
  const double m8c_a[2] = {m[8], m[12]}, m9d_a[2] = {m[9], m[13]};
  const double mae_a[2] = {m[10], m[14]}, mbf_a[2] = {m[11], m[15]};
  const float64x2_t m04 = vld1q_f64(m04_a), m15 = vld1q_f64(m15_a);
  const float64x2_t m26 = vld1q_f64(m26_a), m37 = vld1q_f64(m37_a);
  const float64x2_t m8c = vld1q_f64(m8c_a), m9d = vld1q_f64(m9d_a);
  const float64x2_t mae = vld1q_f64(mae_a), mbf = vld1q_f64(mbf_a);
  const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
  uint32x4_t bad_vec = vdupq_n_u32(0u);
  for (int i = ch.start; i < ch.end; ++i) {
    const double px = pos[3 * i + 0];
    const double py = pos[3 * i + 1];
    const double pz = pos[3 * i + 2];
    float64x2_t c01 = vaddq_f64(
        vfmaq_n_f64(vfmaq_n_f64(vmulq_n_f64(m15, py), m04, px), m26, pz), m37);
    float64x2_t c23 = vaddq_f64(
        vfmaq_n_f64(vfmaq_n_f64(vmulq_n_f64(m9d, py), m8c, px), mae, pz), mbf);
    float32x4_t clip4 = vcvt_high_f32_f64(vcvt_f32_f64(c01), c23);
    Vertex &v = dst[i];
    vst1q_f32(v.clip, clip4);
    v.uv[0] = uv[2 * i + 0];
    v.uv[1] = uv[2 * i + 1];
    v.normal[0] = float(nrm[3 * i + 0]);
    v.normal[1] = float(nrm[3 * i + 1]);
    v.normal[2] = float(nrm[3 * i + 2]);
    float32x4_t col4 = vld1q_f32(col + 4 * i);
    vst1q_f32(v.color, col4);
    if (cw)
      cw[i] = vgetq_lane_f64(c23, 1);
    bad_vec = vorrq_u32(
        bad_vec,
        vceqq_u32(vandq_u32(vreinterpretq_u32_f32(clip4), exp_mask), exp_mask));
    bad_vec = vorrq_u32(
        bad_vec,
        vceqq_u32(vandq_u32(vreinterpretq_u32_f32(col4), exp_mask), exp_mask));
    if (!std::isfinite(v.uv[0]) || !std::isfinite(v.uv[1]) ||
        !std::isfinite(v.normal[0]) || !std::isfinite(v.normal[1]) ||
        !std::isfinite(v.normal[2])) {
      bad = true;
    }
  }
  if (bad || vmaxvq_u32(bad_vec))
    ctx.invalid->store(1, std::memory_order_relaxed);
#else
  for (int i = ch.start; i < ch.end; ++i) {
    const double px = pos[3 * i + 0];
    const double py = pos[3 * i + 1];
    const double pz = pos[3 * i + 2];
    const double c0 = m[0] * px + m[1] * py + m[2] * pz + m[3];
    const double c1 = m[4] * px + m[5] * py + m[6] * pz + m[7];
    const double c2 = m[8] * px + m[9] * py + m[10] * pz + m[11];
    const double c3 = m[12] * px + m[13] * py + m[14] * pz + m[15];
    Vertex &v = dst[i];
    v.clip[0] = float(c0);
    v.clip[1] = float(c1);
    v.clip[2] = float(c2);
    v.clip[3] = float(c3);
    v.uv[0] = uv[2 * i + 0];
    v.uv[1] = uv[2 * i + 1];
    v.normal[0] = float(nrm[3 * i + 0]);
    v.normal[1] = float(nrm[3 * i + 1]);
    v.normal[2] = float(nrm[3 * i + 2]);
    v.color[0] = col[4 * i + 0];
    v.color[1] = col[4 * i + 1];
    v.color[2] = col[4 * i + 2];
    v.color[3] = col[4 * i + 3];
    if (cw)
      cw[i] = c3;
    if (!std::isfinite(v.clip[0]) || !std::isfinite(v.clip[1]) ||
        !std::isfinite(v.clip[2]) || !std::isfinite(v.clip[3]) ||
        !std::isfinite(v.uv[0]) || !std::isfinite(v.uv[1]) ||
        !std::isfinite(v.normal[0]) || !std::isfinite(v.normal[1]) ||
        !std::isfinite(v.normal[2]) || !std::isfinite(v.color[0]) ||
        !std::isfinite(v.color[1]) || !std::isfinite(v.color[2]) ||
        !std::isfinite(v.color[3])) {
      bad = true;
    }
  }
  if (bad)
    ctx.invalid->store(1, std::memory_order_relaxed);
#endif
}

struct TriRef {
  uint32_t tile;
  uint32_t tri_idx;
};

struct BatchTriPrefix {
  int batch_idx;
  int tri_start;
  int tri_end;
  int vert_offset;
};

struct ColorBinning {
  std::vector<SetupTri> tris;
  std::vector<uint32_t> tile_offsets;
  std::vector<uint32_t> tile_bins;
};

struct ColorChunkBuf {
  std::vector<SetupTri> tris;
  std::vector<Vertex> extra_verts;
  std::vector<TriRef> refs;
  std::vector<float> extra_tan; // extra_verts と同じ並びの接線・従接線
};

struct ColorArena {
  std::vector<Vertex> verts;
  std::vector<double> clip_w_f64;
  std::vector<int> vert_offsets;
  std::vector<ColorChunkBuf> chunks;
  std::vector<uint32_t> chunk_tile_counts;
  std::vector<uint32_t> chunk_write_off;
  ColorBinning opaque;
  ColorBinning blend;
  std::vector<uint8_t> tile_owner_vis;
  std::vector<float> tanframes; // verts と同じ並び。法線マップがなければ空
};

static void bin_opaque_color(const BatchDesc *batches, int num_batches,
                             std::vector<Vertex> &verts,
                             const std::vector<int> &vert_offsets, int dst_w,
                             int dst_h, int tile_dim, int tiles_x, int tiles_y,
                             int probe_owner_idx, ColorArena &arena) {
  const int num_tiles = tiles_x * tiles_y;
  ColorBinning &out = arena.opaque;
  out.tile_offsets.assign(size_t(num_tiles) + 1, 0);
  out.tris.clear();
  out.tile_bins.clear();

  std::vector<BatchTriPrefix> bmap;
  bmap.reserve(size_t(num_batches));
  int total_opaque = 0;
  for (int b = 0; b < num_batches; ++b) {
    if (batches[b].mat->cutoff == -2.f || batches[b].n_tris <= 0)
      continue;
    bmap.push_back(
        {b, total_opaque, total_opaque + batches[b].n_tris, vert_offsets[b]});
    total_opaque += batches[b].n_tris;
  }
  if (total_opaque == 0)
    return;

  const int nr = (total_opaque < 4096) ? 1 : std::min(36, (total_opaque + 2047) / 2048);
  const int per_chunk = (total_opaque + nr - 1) / nr;
  if (int(arena.chunks.size()) < nr)
    arena.chunks.resize(size_t(nr));
  arena.chunk_tile_counts.assign(size_t(nr) * size_t(num_tiles), 0);

  const uint32_t base_verts = uint32_t(verts.size());

  struct Ctx {
    const BatchDesc *batches;
    const BatchTriPrefix *bmap;
    int num_bmap;
    const Vertex *verts;
    uint32_t base_verts;
    ColorChunkBuf *chunks;
    uint32_t *counts;
    int total_opaque, per_chunk, dst_w, dst_h, tile_dim, tiles_x, num_tiles,
        probe_owner_idx;
    const float *tanframes;
  };
  Ctx ctx{batches,
          bmap.data(),
          int(bmap.size()),
          verts.data(),
          base_verts,
          arena.chunks.data(),
          arena.chunk_tile_counts.data(),
          total_opaque,
          per_chunk,
          dst_w,
          dst_h,
          tile_dim,
          tiles_x,
          num_tiles,
          probe_owner_idx,
          arena.tanframes.empty() ? nullptr : arena.tanframes.data()};

  auto run_chunk = [](const Ctx &c, size_t ridx) {
    const int g_start = int(ridx) * c.per_chunk;
    const int g_end = std::min(g_start + c.per_chunk, c.total_opaque);
    ColorChunkBuf &co = c.chunks[ridx];
    co.tris.clear();
    co.extra_verts.clear();
    co.refs.clear();
    co.extra_tan.clear();
    if (g_start >= g_end)
      return;
    uint32_t *tcounts = c.counts + ridx * size_t(c.num_tiles);

    int bi = 0;
    {
      int lo = 0, hi = c.num_bmap - 1;
      while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (c.bmap[mid].tri_end <= g_start)
          lo = mid + 1;
        else
          hi = mid;
      }
      bi = lo;
    }

    for (; bi < c.num_bmap && c.bmap[bi].tri_start < g_end; ++bi) {
      const auto &bm = c.bmap[bi];
      const int t_lo = std::max(g_start, bm.tri_start) - bm.tri_start;
      const int t_hi = std::min(g_end, bm.tri_end) - bm.tri_start;
      const BatchDesc &b = c.batches[bm.batch_idx];
      const Material &mat = *b.mat;
      const uint32_t voff = uint32_t(bm.vert_offset);
      const Vertex *bv = c.verts + voff;
      const uint32_t *indices = b.indices;
      const bool mirrored = b.mirrored != 0;
      const uint8_t probe =
          (c.probe_owner_idx >= 0) ? (b.owner_idx == c.probe_owner_idx ? 2 : 1)
                                   : 0;

      auto emit_tri = [&](const Vertex *vbuf, uint32_t i0, uint32_t i1,
                          uint32_t i2, int tri_id, bool is_extra) {
        SetupTri st;
        if (!setup_triangle(st, vbuf, i0, i1, i2, c.dst_w, c.dst_h, mat, tri_id,
                            bm.batch_idx, b.owner_idx, mirrored, probe))
          return;
        if (is_extra) {
          st.vidx[0] |= 0x80000000u;
          st.vidx[1] |= 0x80000000u;
          st.vidx[2] |= 0x80000000u;
        }
        const uint32_t local_idx = uint32_t(co.tris.size());
        co.tris.push_back(st);
        const int tx0 = st.xmin / c.tile_dim;
        const int tx1 = st.xmax / c.tile_dim;
        const int ty0 = st.ymin / c.tile_dim;
        const int ty1 = st.ymax / c.tile_dim;
        for (int ty = ty0; ty <= ty1; ++ty) {
          const uint32_t row_t = uint32_t(ty * c.tiles_x);
          for (int tx = tx0; tx <= tx1; ++tx) {
            const uint32_t tid = row_t + uint32_t(tx);
            co.refs.push_back({tid, local_idx});
            tcounts[tid]++;
          }
        }
      };

      for (int t = t_lo; t < t_hi; ++t) {
        const uint32_t idx0 = indices[3 * t + 0];
        const uint32_t idx1 = indices[3 * t + 1];
        const uint32_t idx2 = indices[3 * t + 2];
        const Vertex &va = bv[idx0];
        const Vertex &vb = bv[idx1];
        const Vertex &vc = bv[idx2];
        const uint8_t ca = clip_outcode(va);
        const uint8_t cb = clip_outcode(vb);
        const uint8_t cc = clip_outcode(vc);
        const uint8_t any_out = ca | cb | cc;
        if (any_out == 0) {
          emit_tri(c.verts, voff + idx0, voff + idx1, voff + idx2,
                   b.first_id + t, false);
          continue;
        }
        if ((ca & cb & cc) != 0)
          continue;
        SurfaceClip clipped;
        const float *frames =
            (c.tanframes && needs_tangent_frame(b))
                ? c.tanframes + kTangentStride * voff
                : nullptr;
        clipped.run(va, vb, vc, any_out, frames, idx0, idx1, idx2);
        const int size = clipped.size;
        const Vertex *poly = clipped.vertices[clipped.side];
        if (size >= 3) {
          const uint32_t ebase = uint32_t(co.extra_verts.size());
          for (int i = 0; i < size; ++i)
            co.extra_verts.push_back(poly[i]);
          if (c.tanframes)
            clipped.append_frames(co.extra_tan, frames != nullptr);
          for (int i = 1; i + 1 < size; ++i)
            emit_tri(co.extra_verts.data(), ebase, ebase + uint32_t(i),
                     ebase + uint32_t(i + 1), b.first_id + t, true);
        }
      }
    }
  };

#ifdef __APPLE__
  if (nr > 1) {
    struct Bridge {
      const Ctx *ctx;
      decltype(run_chunk) fn;
    };
    Bridge br{&ctx, run_chunk};
    raster_apply(size_t(nr),
                     &br, [](void *p, size_t ridx) {
                       const auto *b = static_cast<const Bridge *>(p);
                       b->fn(*b->ctx, ridx);
                     });
  } else
#endif
  {
    for (int i = 0; i < nr; ++i)
      run_chunk(ctx, i);
  }

  std::vector<uint32_t> tri_base(size_t(nr) + 1, 0);
  std::vector<uint32_t> extra_base(size_t(nr) + 1, base_verts);
  for (int r = 0; r < nr; ++r) {
    tri_base[r + 1] = tri_base[r] + uint32_t(arena.chunks[r].tris.size());
    extra_base[r + 1] =
        extra_base[r] + uint32_t(arena.chunks[r].extra_verts.size());
  }
  const uint32_t total_tris = tri_base[nr];
  if (total_tris == 0)
    return;

  if (extra_base[nr] > base_verts) {
    verts.resize(extra_base[nr]);
    for (int r = 0; r < nr; ++r) {
      const auto &ev = arena.chunks[r].extra_verts;
      if (!ev.empty())
        std::memcpy(verts.data() + extra_base[r], ev.data(),
                    ev.size() * sizeof(Vertex));
    }
    if (!arena.tanframes.empty()) {
      arena.tanframes.resize(size_t(extra_base[nr]) * kTangentStride);
      for (int r = 0; r < nr; ++r) {
        const auto &et = arena.chunks[r].extra_tan;
        if (!et.empty())
          std::memcpy(arena.tanframes.data() + size_t(extra_base[r]) * kTangentStride,
                      et.data(), et.size() * sizeof(float));
      }
    }
  }

  out.tris.resize(total_tris);
  arena.chunk_write_off.resize(size_t(nr) * size_t(num_tiles));
  uint32_t cursor = 0;
  for (int t = 0; t < num_tiles; ++t) {
    out.tile_offsets[t] = cursor;
    for (int r = 0; r < nr; ++r) {
      arena.chunk_write_off[size_t(r) * size_t(num_tiles) + size_t(t)] = cursor;
      cursor +=
          arena.chunk_tile_counts[size_t(r) * size_t(num_tiles) + size_t(t)];
    }
  }
  out.tile_offsets[num_tiles] = cursor;
  out.tile_bins.resize(cursor);

  struct ScatterCtx {
    ColorChunkBuf *chunks;
    const uint32_t *tri_base;
    const uint32_t *extra_base;
    uint32_t *write_off;
    SetupTri *all_tris;
    uint32_t *tile_bins;
    int num_tiles;
  };
  ScatterCtx sc{arena.chunks.data(), tri_base.data(), extra_base.data(),
                arena.chunk_write_off.data(), out.tris.data(),
                out.tile_bins.data(), num_tiles};

  auto scatter_chunk = [](const ScatterCtx &c, size_t r) {
    ColorChunkBuf &co = c.chunks[r];
    const uint32_t tbase = c.tri_base[r];
    const uint32_t ebase = c.extra_base[r];
    SetupTri *dst = c.all_tris + tbase;
    const size_t nt = co.tris.size();
    for (size_t i = 0; i < nt; ++i) {
      SetupTri st = co.tris[i];
      if (st.vidx[0] & 0x80000000u) {
        st.vidx[0] = (st.vidx[0] & 0x7FFFFFFFu) + ebase;
        st.vidx[1] = (st.vidx[1] & 0x7FFFFFFFu) + ebase;
        st.vidx[2] = (st.vidx[2] & 0x7FFFFFFFu) + ebase;
      }
      dst[i] = st;
    }
    uint32_t *wo = c.write_off + r * size_t(c.num_tiles);
    for (const TriRef &ref : co.refs) {
      c.tile_bins[wo[ref.tile]++] = tbase + ref.tri_idx;
    }
  };

#ifdef __APPLE__
  if (nr > 1 && total_tris >= 2048) {
    struct Bridge {
      const ScatterCtx *ctx;
      decltype(scatter_chunk) fn;
    };
    Bridge br{&sc, scatter_chunk};
    raster_apply(size_t(nr),
                     &br, [](void *p, size_t r) {
                       const auto *b = static_cast<const Bridge *>(p);
                       b->fn(*b->ctx, r);
                     });
  } else
#endif
  {
    for (int r = 0; r < nr; ++r)
      scatter_chunk(sc, size_t(r));
  }
}

static void bin_blend_color(const BatchDesc *batches, int num_batches,
                            std::vector<Vertex> &verts,
                            const double *clip_w_f64,
                            const std::vector<int> &vert_offsets, int dst_w,
                            int dst_h, int tile_dim, int tiles_x, int tiles_y,
                            int probe_owner_idx, ColorBinning &out,
                            std::vector<float> &tanframes) {
  const int num_tiles = tiles_x * tiles_y;
  out.tile_offsets.assign(size_t(num_tiles) + 1, 0);
  out.tris.clear();
  out.tile_bins.clear();

  struct BlendEntry {
    double depth;
    int batch_idx;
    int tri_idx, queue, layer_order;
  };
  std::vector<BlendEntry> entries;
  for (int b = 0; b < num_batches; ++b) {
    if (batches[b].mat->cutoff != -2.f)
      continue;
    const int queue = batches[b].mat->mode >= 3 ? batches[b].mat->queue : 19;
    const int layer_order = batches[b].mat->layer_order;
    const double *cw = clip_w_f64 + vert_offsets[b];
    const uint32_t *ids = batches[b].indices;
    const int nt = batches[b].n_tris;
    entries.reserve(entries.size() + size_t(nt));
    for (int t = 0; t < nt; ++t) {
      const double d =
          (cw[ids[3 * t + 0]] + cw[ids[3 * t + 1]] + cw[ids[3 * t + 2]]) / 3.0;
      entries.push_back({d, b, t, queue, layer_order});
    }
  }
  if (entries.empty())
    return;

  std::stable_sort(entries.begin(), entries.end(),
                   [](const BlendEntry &a, const BlendEntry &b) {
                     if (a.queue != b.queue)
                       return a.queue < b.queue;
                     if (a.layer_order != b.layer_order)
                       return a.layer_order < b.layer_order;
                     return a.depth > b.depth;
                   });

  std::vector<TriRef> refs;
  std::vector<uint32_t> counts(size_t(num_tiles), 0);
  out.tris.reserve(entries.size());
  refs.reserve(entries.size() * 2);

  for (const auto &ent : entries) {
    const BatchDesc &b = batches[ent.batch_idx];
    const Material &mat = *b.mat;
    const uint32_t voff = uint32_t(vert_offsets[ent.batch_idx]);
    const uint32_t *ids = b.indices + 3 * ent.tri_idx;
    const bool mirrored = b.mirrored != 0;
    const uint8_t probe =
        (probe_owner_idx >= 0) ? (b.owner_idx == probe_owner_idx ? 2 : 1) : 0;
    const int tri_id = b.first_id;

    auto emit = [&](uint32_t i0, uint32_t i1, uint32_t i2) {
      SetupTri st;
      if (!setup_triangle(st, verts.data(), i0, i1, i2, dst_w, dst_h, mat,
                          tri_id, ent.batch_idx, b.owner_idx, mirrored, probe))
        return;
      const uint32_t idx = uint32_t(out.tris.size());
      out.tris.push_back(st);
      const int tx0 = st.xmin / tile_dim;
      const int tx1 = st.xmax / tile_dim;
      const int ty0 = st.ymin / tile_dim;
      const int ty1 = st.ymax / tile_dim;
      for (int ty = ty0; ty <= ty1; ++ty) {
        const uint32_t row_t = uint32_t(ty * tiles_x);
        for (int tx = tx0; tx <= tx1; ++tx) {
          const uint32_t tid = row_t + uint32_t(tx);
          refs.push_back({tid, idx});
          counts[tid]++;
        }
      }
    };

    const uint32_t v0 = voff + ids[0], v1 = voff + ids[1], v2 = voff + ids[2];
    const Vertex va = verts[v0], vb = verts[v1], vc = verts[v2];
    const uint8_t ca = clip_outcode(va);
    const uint8_t cb = clip_outcode(vb);
    const uint8_t cc = clip_outcode(vc);
    const uint8_t any_out = ca | cb | cc;
    if (any_out == 0) {
      emit(v0, v1, v2);
      continue;
    }
    if ((ca & cb & cc) != 0)
      continue;
    SurfaceClip clipped;
    const float *frames =
        (!tanframes.empty() && needs_tangent_frame(b))
            ? tanframes.data()
            : nullptr;
    clipped.run(va, vb, vc, any_out, frames, v0, v1, v2);
    const int size = clipped.size;
    const Vertex *poly = clipped.vertices[clipped.side];
    if (size >= 3) {
      const uint32_t ebase = uint32_t(verts.size());
      for (int i = 0; i < size; ++i)
        verts.push_back(poly[i]);
      if (!tanframes.empty())
        clipped.append_frames(tanframes, frames != nullptr);
      for (int i = 1; i + 1 < size; ++i)
        emit(ebase, ebase + uint32_t(i), ebase + uint32_t(i + 1));
    }
  }

  uint32_t cursor = 0;
  for (int t = 0; t < num_tiles; ++t) {
    out.tile_offsets[t] = cursor;
    cursor += counts[t];
  }
  out.tile_offsets[num_tiles] = cursor;
  out.tile_bins.resize(cursor);
  std::vector<uint32_t> write_off(out.tile_offsets.begin(),
                                  out.tile_offsets.begin() + num_tiles);
  for (const TriRef &ref : refs) {
    out.tile_bins[write_off[ref.tile]++] = ref.tri_idx;
  }
}

static int transform_all_batches(const BatchDesc *batches, int num_batches,
                                 const double *mvp, bool need_clip_w_f64,
                                 std::vector<Vertex> &verts,
                                 std::vector<double> &clip_w_f64,
                                 std::vector<int> &vert_offsets,
                                 std::vector<float> *tanframes = nullptr) {
  vert_offsets.resize(size_t(num_batches));
  int total_verts = 0;
  constexpr int kVertChunk = 4096;
  std::vector<TransformBatchChunk> chunks;
  chunks.reserve(size_t(num_batches) * 2);
  for (int b = 0; b < num_batches; ++b) {
    vert_offsets[b] = total_verts;
    int nv = batches[b].n_verts;
    for (int s = 0; s < nv; s += kVertChunk)
      chunks.push_back({b, s, std::min(s + kVertChunk, nv), total_verts});
    total_verts += nv;
  }
  verts.resize(size_t(total_verts));
  if (need_clip_w_f64)
    clip_w_f64.resize(size_t(total_verts));
  if (tanframes)
    tanframes->resize(size_t(total_verts) * kTangentStride);
  std::atomic<int> invalid{0};
  TransformContext tctx{batches,
                        chunks.data(),
                        mvp,
                        verts.data(),
                        need_clip_w_f64 ? clip_w_f64.data() : nullptr,
                        &invalid,
                        tanframes ? tanframes->data() : nullptr};
#ifdef __APPLE__
  if (total_verts >= 8192 && chunks.size() > 1) {
    raster_apply(chunks.size(),
                     &tctx, [](void *p, size_t idx) {
                       transform_verts_chunk(
                           *static_cast<const TransformContext *>(p), idx);
                     });
  } else
#endif
  {
    for (size_t i = 0; i < chunks.size(); ++i)
      transform_verts_chunk(tctx, i);
  }
  // 頂点変換とフレームの初期化が全チャンクで終わってから、面を頂点に集約する。
  if (tanframes)
    v4::build_strands(batches, num_batches, vert_offsets, tanframes->data());
  return invalid.load(std::memory_order_relaxed);
}

// ============================================================================
// 超スリム DepthOnly 専用エンジン（96B DepthSetupTri + 並列 scatter + 事前AABB）
// ============================================================================
struct BatchAABB {
  double lo[3], hi[3];
  uint8_t valid;
  uint8_t nonfinite;
};

struct DepthChunkBuf {
  std::vector<DepthSetupTri> tris;
  std::vector<DepthMaskInfo> masks;
  std::vector<TriRef> refs;
};

struct DepthArena {
  std::vector<DepthVert> verts;
  std::vector<int> vert_offsets;
  std::vector<DepthChunkBuf> chunks;
  std::vector<uint32_t> chunk_tile_counts;
  std::vector<uint32_t> chunk_write_off;
  std::vector<DepthSetupTri> tris;
  std::vector<DepthMaskInfo> masks;
  std::vector<uint32_t> tile_offsets;
  std::vector<uint32_t> tile_bins;
};

static void compute_batch_aabbs(const BatchDesc *batches, int num_batches,
                                std::vector<BatchAABB> &aabbs) {
  aabbs.resize(size_t(num_batches));
  struct AabbCtx {
    const BatchDesc *batches;
    BatchAABB *aabbs;
  };
  AabbCtx ctx{batches, aabbs.data()};
  auto run_b = [](const AabbCtx &c, size_t b) {
    const BatchDesc &bd = c.batches[b];
    BatchAABB &ab = c.aabbs[b];
    if (bd.n_verts <= 0 || bd.mat->cutoff == -2.f) {
      ab.valid = 0;
      ab.nonfinite = 0;
      return;
    }
    const double *p = bd.pos;
    double lo0 = p[0], lo1 = p[1], lo2 = p[2];
    double hi0 = lo0, hi1 = lo1, hi2 = lo2;
    for (int i = 1; i < bd.n_verts; ++i) {
      const double x = p[3 * i + 0], y = p[3 * i + 1], z = p[3 * i + 2];
      if (x < lo0) lo0 = x;
      if (x > hi0) hi0 = x;
      if (y < lo1) lo1 = y;
      if (y > hi1) hi1 = y;
      if (z < lo2) lo2 = z;
      if (z > hi2) hi2 = z;
    }
    ab.lo[0] = lo0; ab.lo[1] = lo1; ab.lo[2] = lo2;
    ab.hi[0] = hi0; ab.hi[1] = hi1; ab.hi[2] = hi2;
    ab.valid = 1;
    ab.nonfinite = (!std::isfinite(lo0) || !std::isfinite(lo1) ||
                    !std::isfinite(lo2) || !std::isfinite(hi0) ||
                    !std::isfinite(hi1) || !std::isfinite(hi2))
                       ? 1
                       : 0;
  };
#ifdef __APPLE__
  if (num_batches >= 8) {
    struct Bridge {
      const AabbCtx *ctx;
      decltype(run_b) fn;
    };
    Bridge br{&ctx, run_b};
    raster_apply(size_t(num_batches),
                     &br, [](void *p, size_t b) {
                       const auto *brp = static_cast<const Bridge *>(p);
                       brp->fn(*brp->ctx, b);
                     });
  } else
#endif
  {
    for (int b = 0; b < num_batches; ++b)
      run_b(ctx, size_t(b));
  }
}

static inline bool aabb_in_frustum(const BatchAABB &ab, const double *m) {
  if (!ab.valid)
    return false;
  if (ab.nonfinite)
    return true;
  uint8_t all_out = 0x3Fu;
  for (int ix = 0; ix < 2; ++ix) {
    const double x = ix ? ab.hi[0] : ab.lo[0];
    for (int iy = 0; iy < 2; ++iy) {
      const double y = iy ? ab.hi[1] : ab.lo[1];
      for (int iz = 0; iz < 2; ++iz) {
        const double z = iz ? ab.hi[2] : ab.lo[2];
        float c[4] = {
            float(m[0] * x + m[1] * y + m[2] * z + m[3]),
            float(m[4] * x + m[5] * y + m[6] * z + m[7]),
            float(m[8] * x + m[9] * y + m[10] * z + m[11]),
            float(m[12] * x + m[13] * y + m[14] * z + m[15]),
        };
        all_out &= clip_outcode_f4(c);
        if (all_out == 0)
          return true;
      }
    }
  }
  return false;
}

static inline bool setup_depth_tri_slim(DepthSetupTri &out, DepthMaskInfo &mi,
                                        bool &wrote_mask, const float c0[4],
                                        const float c1[4], const float c2[4],
                                        int dst_w, int dst_h,
                                        const Material &mat, int batch_idx,
                                        bool mirrored, const float *uv0,
                                        const float *uv1, const float *uv2,
                                        float a0, float a1, float a2) {
  const float *cs[3] = {c0, c1, c2};
  Point p[3];
  for (int i = 0; i < 3; ++i) {
    if (cs[i][3] <= 0.f)
      return false;
    p[i] = {
        std::llround((1.0 + double(cs[i][0]) / cs[i][3]) * dst_w * subpixel /
                     2.0),
        std::llround((1.0 - double(cs[i][1]) / cs[i][3]) * dst_h * subpixel /
                     2.0)};
  }
  int64_t area = edge(p[0], p[1], p[2]);
  const bool front = (area < 0) != mirrored;
  if (area == 0 || (!front && !mat.double_sided))
    return false;
  int ord[3] = {0, 1, 2};
  if (area < 0) {
    std::swap(p[1], p[2]);
    std::swap(cs[1], cs[2]);
    std::swap(ord[1], ord[2]);
    area = -area;
  }
  const int xmin =
      std::max(0, int(std::min({p[0].x, p[1].x, p[2].x}) / subpixel));
  const int ymin =
      std::max(0, int(std::min({p[0].y, p[1].y, p[2].y}) / subpixel));
  const int xmax = std::min(
      dst_w - 1, int(std::max({p[0].x, p[1].x, p[2].x}) / subpixel));
  const int ymax = std::min(
      dst_h - 1, int(std::max({p[0].y, p[1].y, p[2].y}) / subpixel));
  if (xmin > xmax || ymin > ymax)
    return false;

  out.area = area;
  out.xmin = int16_t(xmin);
  out.ymin = int16_t(ymin);
  out.xmax = int16_t(xmax);
  out.ymax = int16_t(ymax);
  out.mask_idx = -1;
  wrote_mask = (mat.cutoff > 0.f);
  if (wrote_mask)
    mi.batch_idx = batch_idx;

  for (int i = 0; i < 3; ++i) {
    out.px[i] = int32_t(p[i].x);
    out.py[i] = int32_t(p[i].y);
    const double rw = 1.0 / cs[i][3];
    out.z[i] = cs[i][2] * rw;
    const Point &pa = p[(i + 1) % 3];
    const Point &pb = p[(i + 2) % 3];
    out.bias[i] = top_left(pa, pb) ? 0 : -1;
    out.dx[i] = int32_t(-(pb.y - pa.y) * subpixel);
    out.dy[i] = int32_t((pb.x - pa.x) * subpixel);
    if (wrote_mask) {
      mi.rw[i] = rw;
      const float *uvs[3] = {uv0, uv1, uv2};
      const float as[3] = {a0, a1, a2};
      mi.uv[i][0] = uvs[ord[i]][0];
      mi.uv[i][1] = uvs[ord[i]][1];
      mi.alpha[i] = as[ord[i]];
    }
  }
  return true;
}

static int render_depth_tiled_impl(int width, int height, const double *mvp,
                                   const BatchDesc *batches, int num_batches,
                                   float *out_depth,
                                   const BatchAABB *precomputed_aabbs) {
  const int total_px = width * height;
  const float inf = std::numeric_limits<float>::infinity();
  if (num_batches <= 0) {
    std::fill(out_depth, out_depth + total_px, inf);
    return 0;
  }

  static thread_local DepthArena arena;
  arena.vert_offsets.resize(size_t(num_batches));

  int total_verts = 0;
  std::vector<BatchTriPrefix> bmap;
  bmap.reserve(size_t(num_batches));
  int total_tris = 0;
  constexpr int kVertChunk = 8192;
  std::vector<TransformBatchChunk> vchunks;
  vchunks.reserve(size_t(num_batches) * 2);

  for (int b = 0; b < num_batches; ++b) {
    if (batches[b].mat->mode == 4 || batches[b].mat->cutoff == -2.f || batches[b].n_tris <= 0)
      continue;
    if (precomputed_aabbs && !aabb_in_frustum(precomputed_aabbs[b], mvp))
      continue;
    arena.vert_offsets[b] = total_verts;
    int nv = batches[b].n_verts;
    for (int s = 0; s < nv; s += kVertChunk)
      vchunks.push_back({b, s, std::min(s + kVertChunk, nv), total_verts});
    bmap.push_back(
        {b, total_tris, total_tris + batches[b].n_tris, total_verts});
    total_verts += nv;
    total_tris += batches[b].n_tris;
  }
  if (total_tris == 0) {
    std::fill(out_depth, out_depth + total_px, inf);
    return 0;
  }

  // 1. 頂点変換（18コア並列）
  arena.verts.resize(size_t(total_verts));
  std::atomic<int> invalid{0};
  struct DVertCtx {
    const BatchDesc *batches;
    const TransformBatchChunk *chunks;
    const double *mvp;
    DepthVert *verts;
    std::atomic<int> *invalid;
  };
  DVertCtx vctx{batches, vchunks.data(), mvp, arena.verts.data(), &invalid};

  auto run_vchunk = [](const DVertCtx &c, size_t idx) {
    const auto &ch = c.chunks[idx];
    const BatchDesc &b = c.batches[ch.batch_idx];
    const double *m = c.mvp;
    const double *pos = b.pos;
    DepthVert *dst = c.verts + ch.vert_offset;
#if defined(__aarch64__)
    const double m04_a[2] = {m[0], m[4]}, m15_a[2] = {m[1], m[5]};
    const double m26_a[2] = {m[2], m[6]}, m37_a[2] = {m[3], m[7]};
    const double m8c_a[2] = {m[8], m[12]}, m9d_a[2] = {m[9], m[13]};
    const double mae_a[2] = {m[10], m[14]}, mbf_a[2] = {m[11], m[15]};
    const float64x2_t m04 = vld1q_f64(m04_a), m15 = vld1q_f64(m15_a);
    const float64x2_t m26 = vld1q_f64(m26_a), m37 = vld1q_f64(m37_a);
    const float64x2_t m8c = vld1q_f64(m8c_a), m9d = vld1q_f64(m9d_a);
    const float64x2_t mae = vld1q_f64(mae_a), mbf = vld1q_f64(mbf_a);
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t bad_vec = vdupq_n_u32(0u);
    for (int i = ch.start; i < ch.end; ++i) {
      const double px = pos[3 * i + 0];
      const double py = pos[3 * i + 1];
      const double pz = pos[3 * i + 2];
      float64x2_t c01 = vaddq_f64(
          vfmaq_n_f64(vfmaq_n_f64(vmulq_n_f64(m15, py), m04, px), m26, pz),
          m37);
      float64x2_t c23 = vaddq_f64(
          vfmaq_n_f64(vfmaq_n_f64(vmulq_n_f64(m9d, py), m8c, px), mae, pz),
          mbf);
      float32x4_t clip4 = vcvt_high_f32_f64(vcvt_f32_f64(c01), c23);
      vst1q_f32(dst[i].clip, clip4);
      bad_vec = vorrq_u32(
          bad_vec,
          vceqq_u32(vandq_u32(vreinterpretq_u32_f32(clip4), exp_mask),
                    exp_mask));
    }
    if (vmaxvq_u32(bad_vec))
      c.invalid->store(1, std::memory_order_relaxed);
#else
    bool bad = false;
    for (int i = ch.start; i < ch.end; ++i) {
      const double px = pos[3 * i + 0];
      const double py = pos[3 * i + 1];
      const double pz = pos[3 * i + 2];
      float c0 = float(m[0] * px + m[1] * py + m[2] * pz + m[3]);
      float c1 = float(m[4] * px + m[5] * py + m[6] * pz + m[7]);
      float c2 = float(m[8] * px + m[9] * py + m[10] * pz + m[11]);
      float c3 = float(m[12] * px + m[13] * py + m[14] * pz + m[15]);
      dst[i].clip[0] = c0;
      dst[i].clip[1] = c1;
      dst[i].clip[2] = c2;
      dst[i].clip[3] = c3;
      if (!std::isfinite(c0) || !std::isfinite(c1) || !std::isfinite(c2) ||
          !std::isfinite(c3))
        bad = true;
    }
    if (bad)
      c.invalid->store(1, std::memory_order_relaxed);
#endif
  };

#ifdef __APPLE__
  if (total_verts >= 8192 && vchunks.size() > 1) {
    struct Bridge {
      const DVertCtx *ctx;
      decltype(run_vchunk) fn;
    };
    Bridge br{&vctx, run_vchunk};
    raster_apply(vchunks.size(),
                     &br, [](void *p, size_t idx) {
                       const auto *b = static_cast<const Bridge *>(p);
                       b->fn(*b->ctx, idx);
                     });
  } else
#endif
  {
    for (size_t i = 0; i < vchunks.size(); ++i)
      run_vchunk(vctx, i);
  }
  if (invalid.load(std::memory_order_relaxed))
    return -1;

  // 2. クリップ・セットアップ・タイルビンニング（18コア並列）
  const int tile_dim = (width >= 512) ? 64 : 32;
  const int tiles_x = (width + tile_dim - 1) / tile_dim;
  const int tiles_y = (height + tile_dim - 1) / tile_dim;
  const int num_tiles = tiles_x * tiles_y;
  const int nr = (total_tris < 4096) ? 1 : std::min(36, (total_tris + 2047) / 2048);
  const int per_chunk = (total_tris + nr - 1) / nr;
  if (int(arena.chunks.size()) < nr)
    arena.chunks.resize(size_t(nr));
  arena.chunk_tile_counts.assign(size_t(nr) * size_t(num_tiles), 0);

  struct DSetupCtx {
    const BatchDesc *batches;
    const BatchTriPrefix *bmap;
    int num_bmap;
    const DepthVert *verts;
    DepthChunkBuf *chunks;
    uint32_t *counts;
    int total_tris, per_chunk, dst_w, dst_h, tile_dim, tiles_x, num_tiles;
  };
  DSetupCtx sctx{batches,
                 bmap.data(),
                 int(bmap.size()),
                 arena.verts.data(),
                 arena.chunks.data(),
                 arena.chunk_tile_counts.data(),
                 total_tris,
                 per_chunk,
                 width,
                 height,
                 tile_dim,
                 tiles_x,
                 num_tiles};

  auto run_dchunk = [](const DSetupCtx &c, size_t ridx) {
    const int g_start = int(ridx) * c.per_chunk;
    const int g_end = std::min(g_start + c.per_chunk, c.total_tris);
    DepthChunkBuf &co = c.chunks[ridx];
    co.tris.clear();
    co.masks.clear();
    co.refs.clear();
    if (g_start >= g_end)
      return;
    uint32_t *tcounts = c.counts + ridx * size_t(c.num_tiles);

    int bi = 0;
    {
      int lo = 0, hi = c.num_bmap - 1;
      while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (c.bmap[mid].tri_end <= g_start)
          lo = mid + 1;
        else
          hi = mid;
      }
      bi = lo;
    }

    for (; bi < c.num_bmap && c.bmap[bi].tri_start < g_end; ++bi) {
      const auto &bm = c.bmap[bi];
      const int t_lo = std::max(g_start, bm.tri_start) - bm.tri_start;
      const int t_hi = std::min(g_end, bm.tri_end) - bm.tri_start;
      const BatchDesc &b = c.batches[bm.batch_idx];
      const Material &mat = *b.mat;
      const bool has_mask = (mat.cutoff > 0.f);
      const DepthVert *bv = c.verts + bm.vert_offset;
      const uint32_t *indices = b.indices;
      const bool mirrored = b.mirrored != 0;

      auto emit_fast = [&](const float ca[4], const float cb[4],
                           const float cc[4], const float *ua, const float *ub,
                           const float *uc, float aa, float ab, float ac) {
        DepthSetupTri st;
        DepthMaskInfo mi;
        bool wrote_mask = false;
        if (!setup_depth_tri_slim(st, mi, wrote_mask, ca, cb, cc, c.dst_w,
                                  c.dst_h, mat, bm.batch_idx, mirrored, ua, ub,
                                  uc, aa, ab, ac))
          return;
        if (wrote_mask) {
          st.mask_idx = int32_t(co.masks.size());
          co.masks.push_back(mi);
        }
        const uint32_t local_idx = uint32_t(co.tris.size());
        co.tris.push_back(st);
        const int tx0 = st.xmin / c.tile_dim;
        const int tx1 = st.xmax / c.tile_dim;
        const int ty0 = st.ymin / c.tile_dim;
        const int ty1 = st.ymax / c.tile_dim;
        for (int ty = ty0; ty <= ty1; ++ty) {
          const uint32_t row_t = uint32_t(ty * c.tiles_x);
          for (int tx = tx0; tx <= tx1; ++tx) {
            const uint32_t tid = row_t + uint32_t(tx);
            co.refs.push_back({tid, local_idx});
            tcounts[tid]++;
          }
        }
      };

      for (int t = t_lo; t < t_hi; ++t) {
        const uint32_t i0 = indices[3 * t + 0];
        const uint32_t i1 = indices[3 * t + 1];
        const uint32_t i2 = indices[3 * t + 2];
        const float *c0 = bv[i0].clip;
        const float *c1 = bv[i1].clip;
        const float *c2 = bv[i2].clip;
        const uint8_t o0 = clip_outcode_f4(c0);
        const uint8_t o1 = clip_outcode_f4(c1);
        const uint8_t o2 = clip_outcode_f4(c2);
        const uint8_t any_out = o0 | o1 | o2;
        if (any_out == 0) {
          if (!has_mask) {
            emit_fast(c0, c1, c2, nullptr, nullptr, nullptr, 1.f, 1.f, 1.f);
          } else {
            emit_fast(c0, c1, c2, b.uv + 2 * i0, b.uv + 2 * i1, b.uv + 2 * i2,
                      b.color[4 * i0 + 3], b.color[4 * i1 + 3],
                      b.color[4 * i2 + 3]);
          }
          continue;
        }
        if ((o0 & o1 & o2) != 0)
          continue;

        struct ClipDV {
          float c[4], uv[2], a;
        };
        ClipDV bufs[2][12];
        ClipDV *poly = bufs[0], *next = bufs[1];
        auto make_cdv = [&](uint32_t vi, const float *cc) -> ClipDV {
          ClipDV d;
          d.c[0] = cc[0]; d.c[1] = cc[1]; d.c[2] = cc[2]; d.c[3] = cc[3];
          if (has_mask) {
            d.uv[0] = b.uv[2 * vi + 0];
            d.uv[1] = b.uv[2 * vi + 1];
            d.a = b.color[4 * vi + 3];
          } else {
            d.uv[0] = d.uv[1] = 0.f;
            d.a = 1.f;
          }
          return d;
        };
        poly[0] = make_cdv(i0, c0);
        poly[1] = make_cdv(i1, c1);
        poly[2] = make_cdv(i2, c2);
        int size = 3;
        for (int plane = 0; plane < 6 && size; ++plane) {
          if (!(any_out & (1u << plane)))
            continue;
          int nout = 0;
          for (int i = 0; i < size; ++i) {
            const auto &pa = poly[(i + size - 1) % size];
            const auto &pb = poly[i];
            const double da = dist_plane_f4(pa.c, plane);
            const double db = dist_plane_f4(pb.c, plane);
            if ((da < 0 && db > 0) || (da > 0 && db < 0)) {
              const double frac = da / (da - db);
              ClipDV nv{};
              for (int k = 0; k < 4; ++k)
                nv.c[k] = float(pa.c[k] + (double(pb.c[k]) - pa.c[k]) * frac);
              if (has_mask) {
                nv.uv[0] = float(pa.uv[0] + (double(pb.uv[0]) - pa.uv[0]) * frac);
                nv.uv[1] = float(pa.uv[1] + (double(pb.uv[1]) - pa.uv[1]) * frac);
                nv.a = float(pa.a + (double(pb.a) - pa.a) * frac);
              }
              next[nout++] = nv;
            }
            if (db >= 0)
              next[nout++] = pb;
          }
          std::swap(poly, next);
          size = nout;
        }
        for (int i = 1; i + 1 < size; ++i) {
          emit_fast(poly[0].c, poly[i].c, poly[i + 1].c, poly[0].uv,
                    poly[i].uv, poly[i + 1].uv, poly[0].a, poly[i].a,
                    poly[i + 1].a);
        }
      }
    }
  };

#ifdef __APPLE__
  if (nr > 1) {
    struct Bridge {
      const DSetupCtx *ctx;
      decltype(run_dchunk) fn;
    };
    Bridge br{&sctx, run_dchunk};
    raster_apply(size_t(nr),
                     &br, [](void *p, size_t ridx) {
                       const auto *b = static_cast<const Bridge *>(p);
                       b->fn(*b->ctx, ridx);
                     });
  } else
#endif
  {
    for (int i = 0; i < nr; ++i)
      run_dchunk(sctx, i);
  }

  std::vector<uint32_t> tri_base(size_t(nr) + 1, 0);
  std::vector<uint32_t> mask_base(size_t(nr) + 1, 0);
  for (int r = 0; r < nr; ++r) {
    tri_base[r + 1] = tri_base[r] + uint32_t(arena.chunks[r].tris.size());
    mask_base[r + 1] = mask_base[r] + uint32_t(arena.chunks[r].masks.size());
  }
  const uint32_t final_tris = tri_base[nr];
  if (final_tris == 0) {
    std::fill(out_depth, out_depth + total_px, inf);
    return 0;
  }

  arena.tris.resize(final_tris);
  arena.masks.resize(mask_base[nr]);
  arena.tile_offsets.resize(size_t(num_tiles) + 1);
  arena.chunk_write_off.resize(size_t(nr) * size_t(num_tiles));
  uint32_t cursor = 0;
  for (int t = 0; t < num_tiles; ++t) {
    arena.tile_offsets[t] = cursor;
    for (int r = 0; r < nr; ++r) {
      arena.chunk_write_off[size_t(r) * size_t(num_tiles) + size_t(t)] = cursor;
      cursor +=
          arena.chunk_tile_counts[size_t(r) * size_t(num_tiles) + size_t(t)];
    }
  }
  arena.tile_offsets[num_tiles] = cursor;
  arena.tile_bins.resize(cursor);

  // 並列 scatter！
  struct DScatterCtx {
    DepthChunkBuf *chunks;
    const uint32_t *tri_base;
    const uint32_t *mask_base;
    uint32_t *write_off;
    DepthSetupTri *all_tris;
    DepthMaskInfo *all_masks;
    uint32_t *tile_bins;
    int num_tiles;
  };
  DScatterCtx dsc{arena.chunks.data(), tri_base.data(), mask_base.data(),
                  arena.chunk_write_off.data(), arena.tris.data(),
                  arena.masks.data(), arena.tile_bins.data(), num_tiles};

  auto scatter_d = [](const DScatterCtx &c, size_t r) {
    const auto &co = c.chunks[r];
    const uint32_t tbase = c.tri_base[r];
    const uint32_t mbase = c.mask_base[r];
    if (!co.masks.empty())
      std::memcpy(c.all_masks + mbase, co.masks.data(),
                  co.masks.size() * sizeof(DepthMaskInfo));
    if (mbase == 0 || co.masks.empty()) {
      if (!co.tris.empty())
        std::memcpy(c.all_tris + tbase, co.tris.data(),
                    co.tris.size() * sizeof(DepthSetupTri));
    } else {
      DepthSetupTri *dst = c.all_tris + tbase;
      for (size_t i = 0; i < co.tris.size(); ++i) {
        DepthSetupTri st = co.tris[i];
        if (st.mask_idx >= 0)
          st.mask_idx += int32_t(mbase);
        dst[i] = st;
      }
    }
    uint32_t *wo = c.write_off + r * size_t(c.num_tiles);
    for (const TriRef &ref : co.refs)
      c.tile_bins[wo[ref.tile]++] = tbase + ref.tri_idx;
  };

#ifdef __APPLE__
  if (nr > 1 && final_tris >= 2048) {
    struct Bridge {
      const DScatterCtx *ctx;
      decltype(scatter_d) fn;
    };
    Bridge br{&dsc, scatter_d};
    raster_apply(size_t(nr),
                     &br, [](void *p, size_t r) {
                       const auto *b = static_cast<const Bridge *>(p);
                       b->fn(*b->ctx, r);
                     });
  } else
#endif
  {
    for (int r = 0; r < nr; ++r)
      scatter_d(dsc, size_t(r));
  }

  // 3. タイル並列 DepthOnly ラスタライズ
  struct DTileCtx {
    int width, height, tile_dim, tiles_x;
    const BatchDesc *batches;
    const DepthSetupTri *tris;
    const DepthMaskInfo *masks;
    const uint32_t *tile_offsets;
    const uint32_t *tile_bins;
    float *out_depth;
  };
  DTileCtx dtctx{width,
                 height,
                 tile_dim,
                 tiles_x,
                 batches,
                 arena.tris.data(),
                 arena.masks.data(),
                 arena.tile_offsets.data(),
                 arena.tile_bins.data(),
                 out_depth};

  auto render_dtile = [](const DTileCtx &c, size_t tid) {
    const int tx = int(tid) % c.tiles_x;
    const int ty = int(tid) / c.tiles_x;
    const int tx0 = tx * c.tile_dim;
    const int ty0 = ty * c.tile_dim;
    const int tx1 = std::min(tx0 + c.tile_dim, c.width);
    const int ty1 = std::min(ty0 + c.tile_dim, c.height);
    const int tw = tx1 - tx0;
    const int th = ty1 - ty0;
    const float inf_v = std::numeric_limits<float>::infinity();
    const uint32_t begin = c.tile_offsets[tid];
    const uint32_t end = c.tile_offsets[tid + 1];
    if (begin == end) {
      for (int y = ty0; y < ty1; ++y) {
        float *row = c.out_depth + y * c.width + tx0;
        for (int x = 0; x < tw; ++x)
          row[x] = inf_v;
      }
      return;
    }
    float tile_depth[64 * 64];
    const int tpx = tw * th;
    for (int i = 0; i < tpx; ++i)
      tile_depth[i] = inf_v;
    for (uint32_t k = begin; k < end; ++k) {
      const DepthSetupTri &tri = c.tris[c.tile_bins[k]];
      raster_depth_setup_tri(tri, c.masks, c.batches, tile_depth, tx0, ty0, tw,
                             tx1, ty1);
    }
    for (int ly = 0; ly < th; ++ly) {
      std::memcpy(c.out_depth + (ty0 + ly) * c.width + tx0,
                  tile_depth + ly * tw, size_t(tw) * sizeof(float));
    }
  };

#ifdef __APPLE__
  if (num_tiles > 1 && total_px >= 16384) {
    struct Bridge {
      const DTileCtx *ctx;
      decltype(render_dtile) fn;
    };
    Bridge br{&dtctx, render_dtile};
    raster_apply(size_t(num_tiles),
                     &br, [](void *p, size_t tid) {
                       const auto *b = static_cast<const Bridge *>(p);
                       b->fn(*b->ctx, tid);
                     });
  } else
#endif
  {
    for (int tid = 0; tid < num_tiles; ++tid)
      render_dtile(dtctx, size_t(tid));
  }
  return 0;
}

// 小型深度マップ（<= 256x256, 例: 光束シャドウ 128x128 = 64KB）専用のビンニングレス高速ラスタライザ
// タイルビンニング・DepthSetupTri配列・scatter を完全排除し、L1キャッシュ上の 64KB バッファへ直接描画！
static int render_depth_small_direct(int width, int height, const double *mvp,
                                     const BatchDesc *batches, int num_batches,
                                     float *out_depth,
                                     const BatchAABB *precomputed_aabbs) {
  const int total_px = width * height;
  const float inf = std::numeric_limits<float>::infinity();
  if (num_batches <= 0) {
    std::fill(out_depth, out_depth + total_px, inf);
    return 0;
  }

  const bool is_ortho = (mvp[12] == 0.0 && mvp[13] == 0.0 && mvp[14] == 0.0 &&
                         mvp[15] == 1.0);
  int total_verts = 0;
  int total_tris = 0;
  std::vector<BatchTriPrefix> bmap;
  bmap.reserve(size_t(num_batches));
  std::vector<int> active_batches;
  active_batches.reserve(size_t(num_batches));

  for (int b = 0; b < num_batches; ++b) {
    if (batches[b].mat->mode == 4 || batches[b].mat->cutoff == -2.f || batches[b].n_tris <= 0)
      continue;
    if (precomputed_aabbs && !aabb_in_frustum(precomputed_aabbs[b], mvp))
      continue;
    bmap.push_back(
        {b, total_tris, total_tris + batches[b].n_tris, total_verts});
    active_batches.push_back(b);
    total_verts += batches[b].n_verts;
    total_tris += batches[b].n_tris;
  }
  if (total_tris == 0) {
    std::fill(out_depth, out_depth + total_px, inf);
    return 0;
  }

  // スレッドローカルの頂点バッファにコンパクトに一括変換
  static thread_local std::vector<DepthVert> verts;
  verts.resize(size_t(total_verts));
  bool bad = false;
  const double m0 = mvp[0], m1 = mvp[1], m2 = mvp[2], m3 = mvp[3];
  const double m4 = mvp[4], m5 = mvp[5], m6 = mvp[6], m7 = mvp[7];
  const double m8 = mvp[8], m9 = mvp[9], m10 = mvp[10], m11 = mvp[11];
  const double m12 = mvp[12], m13 = mvp[13], m14 = mvp[14], m15 = mvp[15];

  for (const auto &bm : bmap) {
    const BatchDesc &b = batches[bm.batch_idx];
    const double *pos = b.pos;
    DepthVert *dst = verts.data() + bm.vert_offset;
    const int nv = b.n_verts;
    if (is_ortho) {
      for (int i = 0; i < nv; ++i) {
        const double px = pos[3 * i + 0], py = pos[3 * i + 1],
                     pz = pos[3 * i + 2];
        const float c0 = float(m0 * px + m1 * py + m2 * pz + m3);
        const float c1 = float(m4 * px + m5 * py + m6 * pz + m7);
        const float c2 = float(m8 * px + m9 * py + m10 * pz + m11);
        dst[i].clip[0] = c0;
        dst[i].clip[1] = c1;
        dst[i].clip[2] = c2;
        dst[i].clip[3] = 1.f;
        if (!std::isfinite(c0) || !std::isfinite(c1) || !std::isfinite(c2))
          bad = true;
      }
    } else {
      for (int i = 0; i < nv; ++i) {
        const double px = pos[3 * i + 0], py = pos[3 * i + 1],
                     pz = pos[3 * i + 2];
        const float c0 = float(m0 * px + m1 * py + m2 * pz + m3);
        const float c1 = float(m4 * px + m5 * py + m6 * pz + m7);
        const float c2 = float(m8 * px + m9 * py + m10 * pz + m11);
        const float c3 = float(m12 * px + m13 * py + m14 * pz + m15);
        dst[i].clip[0] = c0;
        dst[i].clip[1] = c1;
        dst[i].clip[2] = c2;
        dst[i].clip[3] = c3;
        if (!std::isfinite(c0) || !std::isfinite(c1) || !std::isfinite(c2) ||
            !std::isfinite(c3))
          bad = true;
      }
    }
  }
  if (bad)
    return -1;

  // L1キャッシュ上のローカル 64KB 深度バッファへ直接ラスタライズ！
  static thread_local float local_depth[256 * 256];
  for (int i = 0; i < total_px; ++i)
    local_depth[i] = inf;

  const double sx_scale = width * (subpixel * 0.5);
  const double sy_scale = height * (subpixel * 0.5);

  for (const auto &bm : bmap) {
    const BatchDesc &b = batches[bm.batch_idx];
    const Material &mat = *b.mat;
    const bool has_mask = (mat.cutoff > 0.f);
    const bool mirrored = b.mirrored != 0;
    const DepthVert *bv = verts.data() + bm.vert_offset;
    const uint32_t *indices = b.indices;
    const int nt = b.n_tris;

    auto draw_tri = [&](const float ca[4], const float cb[4],
                        const float cc[4], const float *ua, const float *ub,
                        const float *uc, float aa, float ab, float ac) {
      const float *cs[3] = {ca, cb, cc};
      Point p[3];
      if (is_ortho) {
        for (int i = 0; i < 3; ++i) {
          p[i] = {std::llround((1.0 + double(cs[i][0])) * sx_scale),
                  std::llround((1.0 - double(cs[i][1])) * sy_scale)};
        }
      } else {
        for (int i = 0; i < 3; ++i) {
          if (cs[i][3] <= 0.f)
            return;
          p[i] = {
              std::llround((1.0 + double(cs[i][0]) / cs[i][3]) * sx_scale),
              std::llround((1.0 - double(cs[i][1]) / cs[i][3]) * sy_scale)};
        }
      }
      int64_t area = edge(p[0], p[1], p[2]);
      const bool front = (area < 0) != mirrored;
      if (area == 0 || (!front && !mat.double_sided))
        return;
      int ord[3] = {0, 1, 2};
      if (area < 0) {
        std::swap(p[1], p[2]);
        std::swap(cs[1], cs[2]);
        std::swap(ord[1], ord[2]);
        area = -area;
      }
      const int x0 =
          std::max(0, int(std::min({p[0].x, p[1].x, p[2].x}) / subpixel));
      const int y0 =
          std::max(0, int(std::min({p[0].y, p[1].y, p[2].y}) / subpixel));
      const int x1 = std::min(
          width - 1, int(std::max({p[0].x, p[1].x, p[2].x}) / subpixel));
      const int y1 = std::min(
          height - 1, int(std::max({p[0].y, p[1].y, p[2].y}) / subpixel));
      if (x0 > x1 || y0 > y1)
        return;

      int32_t dx[3], dy[3];
      int8_t bias[3];
      double z[3], rw[3];
      for (int i = 0; i < 3; ++i) {
        rw[i] = is_ortho ? 1.0 : (1.0 / cs[i][3]);
        z[i] = is_ortho ? double(cs[i][2]) : (cs[i][2] * rw[i]);
        const Point &pa = p[(i + 1) % 3];
        const Point &pb = p[(i + 2) % 3];
        bias[i] = top_left(pa, pb) ? 0 : -1;
        dx[i] = int32_t(-(pb.y - pa.y) * subpixel);
        dy[i] = int32_t((pb.x - pa.x) * subpixel);
      }

      const Point start_pt{int64_t(x0) * subpixel + subpixel / 2,
                           int64_t(y0) * subpixel + subpixel / 2};
      int64_t e_row[3] = {edge(p[1], p[2], start_pt),
                          edge(p[2], p[0], start_pt),
                          edge(p[0], p[1], start_pt)};
      const int span_w = x1 - x0;
      const double area_d = double(area);

      if (!has_mask) {
        for (int y = y0; y <= y1; ++y) {
          int klo, khi;
          if (scanline_span(e_row, dx, bias, span_w, klo, khi)) {
            int64_t e0 = e_row[0] + int64_t(klo) * dx[0];
            int64_t e1 = e_row[1] + int64_t(klo) * dx[1];
            int64_t e2 = e_row[2] + int64_t(klo) * dx[2];
            float *drow = local_depth + y * width + (x0 + klo);
            const int count = khi - klo + 1;
            raster_depth_span(e0, e1, e2, dx, z, area_d, drow, count);
          }
          e_row[0] += dy[0];
          e_row[1] += dy[1];
          e_row[2] += dy[2];
        }
      } else {
        const float *uvs[3] = {ua, ub, uc};
        const float as[3] = {aa, ab, ac};
        const float u0x = uvs[ord[0]][0], u0y = uvs[ord[0]][1];
        const float u1x = uvs[ord[1]][0], u1y = uvs[ord[1]][1];
        const float u2x = uvs[ord[2]][0], u2y = uvs[ord[2]][1];
        const float a0v = as[ord[0]], a1v = as[ord[1]], a2v = as[ord[2]];
        const bool has_base_tex = (mat.base.pixels != nullptr);
        for (int y = y0; y <= y1; ++y) {
          int klo, khi;
          if (scanline_span(e_row, dx, bias, span_w, klo, khi)) {
            int64_t e0 = e_row[0] + int64_t(klo) * dx[0];
            int64_t e1 = e_row[1] + int64_t(klo) * dx[1];
            int64_t e2 = e_row[2] + int64_t(klo) * dx[2];
            float *drow = local_depth + y * width + (x0 + klo);
            const int count = khi - klo + 1;
            for (int k = 0; k < count; ++k) {
              const float d = float((e0 * z[0] + e1 * z[1] + e2 * z[2]) / area_d);
              if (d < drow[k]) {
                const double denom = e0 * rw[0] + e1 * rw[1] + e2 * rw[2];
                const float w0 = float(e0 * rw[0] / denom);
                const float w1 = float(e1 * rw[1] / denom);
                const float w2 = float(e2 * rw[2] / denom);
                float base_a = 1.f;
                if (has_base_tex) {
                  float u = 0.f, v = 0.f;
                  u += w0 * u0x; u += w1 * u1x; u += w2 * u2x;
                  v += w0 * u0y; v += w1 * u1y; v += w2 * u2y;
                  base_a = mat.mode >= 3 ? mtoon_base_alpha(mat, b.uv_time, u, v, mat.has_face_uv ? int(a0v) : 0)
                                         : sample_alpha(mat.base, u, v);
                }
                float col_a = 0.f;
                col_a += w0 * a0v; col_a += w1 * a1v; col_a += w2 * a2v;
                if (mat.mode >= 3)
                  col_a = 1.f;
                if (std::clamp(base_a * mat.base_factor[3] * col_a, 0.f, 1.f) >=
                    mat.cutoff)
                  drow[k] = d;
              }
              e0 += dx[0];
              e1 += dx[1];
              e2 += dx[2];
            }
          }
          e_row[0] += dy[0];
          e_row[1] += dy[1];
          e_row[2] += dy[2];
        }
      }
    };

    for (int t = 0; t < nt; ++t) {
      const uint32_t i0 = indices[3 * t + 0];
      const uint32_t i1 = indices[3 * t + 1];
      const uint32_t i2 = indices[3 * t + 2];
      const float *c0 = bv[i0].clip;
      const float *c1 = bv[i1].clip;
      const float *c2 = bv[i2].clip;
      const uint8_t o0 = clip_outcode_f4(c0);
      const uint8_t o1 = clip_outcode_f4(c1);
      const uint8_t o2 = clip_outcode_f4(c2);
      const uint8_t any_out = o0 | o1 | o2;
      if (any_out == 0) {
        if (!has_mask)
          draw_tri(c0, c1, c2, nullptr, nullptr, nullptr, 1.f, 1.f, 1.f);
        else
          draw_tri(c0, c1, c2, b.uv + 2 * i0, b.uv + 2 * i1, b.uv + 2 * i2,
                   b.color[4 * i0 + 3], b.color[4 * i1 + 3],
                   b.color[4 * i2 + 3]);
        continue;
      }
      if ((o0 & o1 & o2) != 0)
        continue;
      struct ClipDV {
        float c[4], uv[2], a;
      };
      ClipDV bufs[2][12];
      ClipDV *poly = bufs[0], *next = bufs[1];
      auto make_cdv = [&](uint32_t vi, const float *cc) -> ClipDV {
        ClipDV d;
        d.c[0] = cc[0]; d.c[1] = cc[1]; d.c[2] = cc[2]; d.c[3] = cc[3];
        if (has_mask) {
          d.uv[0] = b.uv[2 * vi + 0];
          d.uv[1] = b.uv[2 * vi + 1];
          d.a = b.color[4 * vi + 3];
        } else {
          d.uv[0] = d.uv[1] = 0.f;
          d.a = 1.f;
        }
        return d;
      };
      poly[0] = make_cdv(i0, c0);
      poly[1] = make_cdv(i1, c1);
      poly[2] = make_cdv(i2, c2);
      int size = 3;
      for (int plane = 0; plane < 6 && size; ++plane) {
        if (!(any_out & (1u << plane)))
          continue;
        int nout = 0;
        for (int i = 0; i < size; ++i) {
          const auto &pa = poly[(i + size - 1) % size];
          const auto &pb = poly[i];
          const double da = dist_plane_f4(pa.c, plane);
          const double db = dist_plane_f4(pb.c, plane);
          if ((da < 0 && db > 0) || (da > 0 && db < 0)) {
            const double frac = da / (da - db);
            ClipDV nv{};
            for (int k = 0; k < 4; ++k)
              nv.c[k] = float(pa.c[k] + (double(pb.c[k]) - pa.c[k]) * frac);
            if (has_mask) {
              nv.uv[0] = float(pa.uv[0] + (double(pb.uv[0]) - pa.uv[0]) * frac);
              nv.uv[1] = float(pa.uv[1] + (double(pb.uv[1]) - pa.uv[1]) * frac);
              nv.a = float(pa.a + (double(pb.a) - pa.a) * frac);
            }
            next[nout++] = nv;
          }
          if (db >= 0)
            next[nout++] = pb;
        }
        std::swap(poly, next);
        size = nout;
      }
      for (int i = 1; i + 1 < size; ++i)
        draw_tri(poly[0].c, poly[i].c, poly[i + 1].c, poly[0].uv, poly[i].uv,
                 poly[i + 1].uv, poly[0].a, poly[i].a, poly[i + 1].a);
    }
  }

  std::memcpy(out_depth, local_depth, size_t(total_px) * sizeof(float));
  return 0;
}

extern "C" int render_depth_tiled(int width, int height, const double *mvp,
                                  const BatchDesc *batches, int num_batches,
                                  float *out_depth) {
  if (width < 1 || height < 1 || width > 16384 || height > 16384)
    return -1;
  if (width <= 256 && height <= 256)
    return render_depth_small_direct(width, height, mvp, batches, num_batches,
                                     out_depth, nullptr);
  return render_depth_tiled_impl(width, height, mvp, batches, num_batches,
                                 out_depth, nullptr);
}

struct ShaftShadowJob {
  int size;
  int layers;
  double length;
  double mvp[16];
  float *out_depth;
  float *out_coverage;
  double *out_first_blocker;
  int *out_has_blocker;
};

extern "C" int build_shaft_coverage(const float *depth, int size, double length,
                                    int layers, float *out_coverage,
                                    double *out_first_blocker);

// スポット影の深度マップ1枚分。光源の視錐台に入らないバッチは描かない。
struct SpotShadowJob {
  int size;
  double mvp[16];
  float *out_depth;
};

// 平行光シャドウマップ（任意）＋ 光束シャドウマップ N本 ＋ スポット影 を完全同時並列実行！
static int render_shadow_tasks(const BatchDesc *batches, int num_batches,
                               int main_size, const double *main_mvp,
                               float *main_out_depth,
                               const ShaftShadowJob *shaft_jobs, int num_shafts,
                               const SpotShadowJob *spot_jobs, int num_spots) {
  if (main_size < 0 || main_size > 16384 || num_shafts < 0 ||
      (num_shafts && !shaft_jobs) || num_spots < 0 ||
      num_spots > kMaxShadowSpots || (num_spots && !spot_jobs))
    return -1;
  for (int i = 0; i < num_spots; ++i)
    if (spot_jobs[i].size < 2 || spot_jobs[i].size > 16384 ||
        !spot_jobs[i].out_depth)
      return -1;
  for (int i = 0; i < num_shafts; ++i)
    if (shaft_jobs[i].size < 8 || shaft_jobs[i].size > 16384 || shaft_jobs[i].size % 4)
      return -1;
  const bool has_main = (main_size > 0 && main_mvp != nullptr && main_out_depth != nullptr);
  if (!has_main && num_shafts <= 0 && num_spots <= 0)
    return 0;

  std::vector<BatchAABB> aabbs;
  if (num_shafts > 0 || num_spots > 0)
    compute_batch_aabbs(batches, num_batches, aabbs);

  const int total_tasks = (has_main ? 1 : 0) + num_shafts + num_spots;
  std::atomic<int> err{0};

  struct AllShadowCtx {
    const BatchDesc *batches;
    int num_batches;
    bool has_main;
    int main_size;
    const double *main_mvp;
    float *main_out_depth;
    const ShaftShadowJob *shaft_jobs;
    int num_shafts;
    const SpotShadowJob *spot_jobs;
    const BatchAABB *aabbs;
    std::atomic<int> *err;
  };
  AllShadowCtx ctx{batches,
                   num_batches,
                   has_main,
                   main_size,
                   main_mvp,
                   main_out_depth,
                   shaft_jobs,
                   num_shafts,
                   spot_jobs,
                   aabbs.data(),
                   &err};

  auto run_task = [](const AllShadowCtx &c, size_t idx) {
    if (c.has_main && idx == 0) {
      int rc = (c.main_size <= 256)
                   ? render_depth_small_direct(c.main_size, c.main_size,
                                               c.main_mvp, c.batches,
                                               c.num_batches, c.main_out_depth,
                                               nullptr)
                   : render_depth_tiled_impl(c.main_size, c.main_size,
                                             c.main_mvp, c.batches,
                                             c.num_batches, c.main_out_depth,
                                             nullptr);
      if (rc != 0)
        c.err->store(1, std::memory_order_relaxed);
      return;
    }
    const size_t sidx = c.has_main ? (idx - 1) : idx;
    if (sidx >= size_t(c.num_shafts)) {
      const SpotShadowJob &s = c.spot_jobs[sidx - size_t(c.num_shafts)];
      int rc = (s.size <= 256)
                   ? render_depth_small_direct(s.size, s.size, s.mvp, c.batches,
                                               c.num_batches, s.out_depth,
                                               c.aabbs)
                   : render_depth_tiled_impl(s.size, s.size, s.mvp, c.batches,
                                             c.num_batches, s.out_depth,
                                             c.aabbs);
      if (rc != 0)
        c.err->store(1, std::memory_order_relaxed);
      return;
    }
    const ShaftShadowJob &j = c.shaft_jobs[sidx];
    int rc = (j.size <= 256)
                 ? render_depth_small_direct(j.size, j.size, j.mvp, c.batches,
                                             c.num_batches, j.out_depth,
                                             c.aabbs)
                 : render_depth_tiled_impl(j.size, j.size, j.mvp, c.batches,
                                           c.num_batches, j.out_depth,
                                           c.aabbs);
    if (rc != 0) {
      c.err->store(1, std::memory_order_relaxed);
      return;
    }
    *j.out_has_blocker =
        build_shaft_coverage(j.out_depth, j.size, j.length, j.layers,
                             j.out_coverage, j.out_first_blocker);
  };

#ifdef __APPLE__
  if (total_tasks > 1) {
    struct Bridge {
      const AllShadowCtx *ctx;
      decltype(run_task) fn;
    };
    Bridge br{&ctx, run_task};
    raster_apply(size_t(total_tasks),
                     &br, [](void *p, size_t idx) {
                       const auto *b = static_cast<const Bridge *>(p);
                       b->fn(*b->ctx, idx);
                     });
    return err.load(std::memory_order_relaxed) ? -1 : 0;
  }
#endif
  for (int i = 0; i < total_tasks; ++i)
    run_task(ctx, size_t(i));
  return err.load(std::memory_order_relaxed) ? -1 : 0;
}

extern "C" int render_all_shadows(const BatchDesc *batches, int num_batches,
                                  int main_size, const double *main_mvp,
                                  float *main_out_depth,
                                  const ShaftShadowJob *shaft_jobs,
                                  int num_shafts) {
  return render_shadow_tasks(batches, num_batches, main_size, main_mvp,
                             main_out_depth, shaft_jobs, num_shafts, nullptr,
                             0);
}

extern "C" int render_shadows_with_spots(const BatchDesc *batches,
                                         int num_batches, int main_size,
                                         const double *main_mvp,
                                         float *main_out_depth,
                                         const ShaftShadowJob *shaft_jobs,
                                         int num_shafts,
                                         const SpotShadowJob *spot_jobs,
                                         int num_spots) {
  return render_shadow_tasks(batches, num_batches, main_size, main_mvp,
                             main_out_depth, shaft_jobs, num_shafts, spot_jobs,
                             num_spots);
}

extern "C" int render_shaft_shadows_batch(const BatchDesc *batches,
                                          int num_batches,
                                          const ShaftShadowJob *jobs,
                                          int num_jobs) {
  return render_all_shadows(batches, num_batches, 0, nullptr, nullptr, jobs,
                            num_jobs);
}

extern "C" int scene_params_size() { return int(sizeof(SceneRenderParams)); }

// ============================================================================
// 公開 C API: Deferred Tile Shading + Fog Fusion + Resolve 一括タイル並列レンダラ
// ============================================================================
// MSAA相当の 2x2 面内部共有シェーディングパスを noinline で分離し、
// 既定 SSAA パス（run_tile）のコードサイズ・レジスタ割り当てを汚さないようにする。
// tile_samples（180KB）を使わず、シェード→追加ライト→反射→霧を1パスでレジスタ完結する。
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void run_pass2_pixel_shading(
    const SceneRenderParams &P, const Target &shared_target,
    const PreparedFog &prep_fog, const Vertex *verts,
    const ColorBinning &opaque, const LightTile *tile_lights,
    const Reflector *reflectors, uint32_t tile_surface_mask,
    uint32_t tile_fog_mask, int dst_w, int dst_h, int tx0, int ty0, int tw,
    int th, bool need_tile_id, uint8_t *vis, uint8_t vis_flag, float bg0,
    float bg1, float bg2, const float *tile_depth, const int32_t *tile_winner,
    int32_t *tile_id, float *tile_rgb) {
  const PreparedLights *pl = tile_lights ? tile_lights->lights : nullptr;
  for (int by = 0; by < th; by += 2) {
    const int y0 = ty0 + by;
    for (int bx = 0; bx < tw; bx += 2) {
      const int x0 = tx0 + bx;
      const int i00 = by * tw + bx;
      const int i10 = i00 + 1;
      const int i01 = i00 + tw;
      const int i11 = i01 + 1;
      const int32_t s00 = tile_winner[i00];
      if (s00 >= 0 && tile_winner[i10] == s00 && tile_winner[i01] == s00 &&
          tile_winner[i11] == s00) {
        const SetupTri &tri = opaque.tris[s00];
        const Material &mat = *P.batches[tri.batch_idx].mat;
        const Point p0{tri.px[0], tri.py[0]};
        const Point p1{tri.px[1], tri.py[1]};
        const Point p2{tri.px[2], tri.py[2]};
        const Point mid{int64_t(x0 + 1) * subpixel, int64_t(y0 + 1) * subpixel};
        const int64_t e0 = edge(p1, p2, mid);
        const int64_t e1 = edge(p2, p0, mid);
        const int64_t e2 = edge(p0, p1, mid);
        const float avg_d = 0.25f * (tile_depth[i00] + tile_depth[i10] +
                                     tile_depth[i01] + tile_depth[i11]);
        float px[3];
        LightSample ls{};
        Vec3 ray{};
        if (P.fog)
          ray = view_ray(*P.fog, x0, y0, dst_w, dst_h);
        shade_winner_pixel_edges(tri, verts, mat, shared_target, x0, y0, avg_d,
                                 e0, e1, e2, P.fog ? tile_surface_mask : 0u,
                                 P.fog ? &ray : nullptr, px,
                                 pl ? &ls : nullptr, tile_lights);
        if (pl && ls.lit) {
          const double normal[3] = {ls.normal[0], ls.normal[1], ls.normal[2]};
          double world[3];
          pl->unproject((x0 + 1.0) * pl->step_x - 1.0,
                        1.0 - (y0 + 1.0) * pl->step_y, avg_d, world);
          float added[3], shadow[3];
          const bool full = mat.mode == 3;
          accumulate_lights(*tile_lights, world, normal, mat.mode >= 2,
                            full ? ls.shift : mat.shift,
                            std::max(.0001f, 1.f - mat.toony), added,
                            full ? shadow : nullptr);
          for (int ch = 0; ch < 3; ++ch)
            px[ch] += ls.albedo[ch] * added[ch] +
                      (full ? ls.shade[ch] * shadow[ch] : 0.f);
        }
        if (reflectors)
          reflection_shade(reflectors, P.num_reflectors, x0, y0, dst_w, dst_h,
                           tile_depth[i00], px);
        if (P.fog)
          fog_color_prep(prep_fog, ray, double(std::min(1.f, avg_d)),
                         tile_fog_mask, px);
        const int idxs[4] = {i00, i10, i01, i11};
        for (int idx : idxs) {
          float *dpx = tile_rgb + 3 * idx;
          dpx[0] = px[0];
          dpx[1] = px[1];
          dpx[2] = px[2];
          if (need_tile_id)
            tile_id[idx] = tri.tri_id;
        }
        if (vis && tri.owner_idx >= 0)
          vis[tri.owner_idx] |= vis_flag;
      } else {
        const int idxs[4] = {i00, i10, i01, i11};
        const int xs[4] = {x0, x0 + 1, x0, x0 + 1};
        const int ys[4] = {y0, y0, y0 + 1, y0 + 1};
        for (int k = 0; k < 4; ++k) {
          const int i = idxs[k];
          const int x = xs[k], y = ys[k];
          float *dst_px = tile_rgb + 3 * i;
          const int32_t slot = tile_winner[i];
          Vec3 ray{};
          if (P.fog)
            ray = view_ray(*P.fog, x, y, dst_w, dst_h);
          if (slot >= 0) {
            const SetupTri &tri = opaque.tris[slot];
            const Material &mat = *P.batches[tri.batch_idx].mat;
            LightSample ls{};
            shade_winner_pixel(tri, verts, mat, shared_target, x, y,
                               tile_depth[i], P.fog ? tile_surface_mask : 0u,
                               P.fog ? &ray : nullptr, dst_px,
                               pl ? &ls : nullptr, tile_lights);
            if (pl && ls.lit) {
              const double normal[3] = {ls.normal[0], ls.normal[1],
                                        ls.normal[2]};
              double world[3];
              pl->world(x, y, tile_depth[i], world);
              float added[3], shadow[3];
              const bool full = mat.mode == 3;
              accumulate_lights(*tile_lights, world, normal, mat.mode >= 2,
                                full ? ls.shift : mat.shift,
                                std::max(.0001f, 1.f - mat.toony), added,
                                full ? shadow : nullptr);
              for (int ch = 0; ch < 3; ++ch)
                dst_px[ch] += ls.albedo[ch] * added[ch] +
                              (full ? ls.shade[ch] * shadow[ch] : 0.f);
            }
            if (reflectors)
              reflection_shade(reflectors, P.num_reflectors, x, y, dst_w, dst_h,
                               tile_depth[i], dst_px);
            if (need_tile_id)
              tile_id[i] = tri.tri_id;
            if (vis && tri.owner_idx >= 0)
              vis[tri.owner_idx] |= vis_flag;
          } else {
            dst_px[0] = bg0;
            dst_px[1] = bg1;
            dst_px[2] = bg2;
            if (need_tile_id)
              tile_id[i] = -1;
          }
          if (P.fog)
            fog_color_prep(prep_fog, ray, double(std::min(1.f, tile_depth[i])),
                           tile_fog_mask, dst_px);
        }
      }
    }
  }
}

extern "C" int render_scene_tiled(const SceneRenderParams *params) {
  SceneRenderParams local = *params;
  const auto &P = local;
  const int ss = P.ss;
  if (ss < 1 || ss > 4 || P.out_width < 1 || P.out_height < 1 ||
      P.out_width > 16384 / ss || P.out_height > 16384 / ss)
    return -1;
  const int dst_w = P.out_width * ss;
  const int dst_h = P.out_height * ss;

  // 描画呼出しごとの所有バッファ。反射パスと並列フレームでも共有状態を持たない。
  std::vector<Material> face_materials;
  std::vector<BatchDesc> face_batches;
  std::vector<std::vector<float>> hair_masks;
  bool hair_shadow=false;
  for(int i=0;i<P.num_batches;++i)
    hair_shadow |= P.batches[i].mat->face.role==1 && P.batches[i].mat->face.shadow_opacity>0.f;
  if(hair_shadow && P.probe_owner_idx<0) {
    face_batches.assign(P.batches,P.batches+P.num_batches);
    face_materials.resize(P.num_batches);
    hair_masks.resize(P.num_owners);
    const int mh=std::min(P.out_height,512);
    const int mw=std::max(1,int(std::round(double(P.out_width)*mh/P.out_height)));
    for(int owner=0;owner<P.num_owners;++owner) {
      bool receiver=false;
      std::vector<BatchDesc> hair;
      for(int i=0;i<P.num_batches;++i) if(P.batches[i].owner_idx==owner) {
        const FaceLook &f=P.batches[i].mat->face;
        receiver |= f.role==1 && f.shadow_opacity>0.f;
        if(f.role==3) hair.push_back(P.batches[i]);
      }
      if(!receiver || hair.empty()) continue;
      auto &mask=hair_masks[owner]; mask.resize(size_t(mw)*mh);
      if(render_depth_tiled(mw,mh,P.mvp,hair.data(),int(hair.size()),mask.data())!=0) return -1;
      for(int i=0;i<P.num_batches;++i) if(P.batches[i].owner_idx==owner && P.batches[i].mat->face.role==1) {
        face_materials[i]=*P.batches[i].mat;
        FaceLook &f=face_materials[i].face;
        f.hair_depth=mask.data(); f.hair_width=mw; f.hair_height=mh;
        face_batches[i].mat=&face_materials[i];
      }
    }
    local.batches=face_batches.data();
  }

  const int tile_dim = (ss <= 2) ? 32 : (ss == 3 ? 48 : 64);
  const int tiles_x = (dst_w + tile_dim - 1) / tile_dim;
  const int tiles_y = (dst_h + tile_dim - 1) / tile_dim;
  const int num_tiles = tiles_x * tiles_y;

  bool has_blend = false;
  if (P.do_blend) {
    for (int b = 0; b < P.num_batches; ++b) {
      if (P.batches[b].mat->cutoff == -2.f) {
        has_blend = true;
        break;
      }
    }
  }

  bool has_toon = false, has_tangent = false;
  if (P.probe_owner_idx < 0) {
    for (int b = 0; b < P.num_batches; ++b) {
      const Material &mat = *P.batches[b].mat;
      has_toon |= mat.mode >= 3 || mat.pbr || mat.lightmap;
      has_tangent |= needs_tangent_frame(P.batches[b]);
    }
    if (P.ao_capsules && P.num_ao_capsules > 0 && P.ao_strength > 0.f)
      has_toon = true;
  }

  static thread_local ColorArena arena;
  arena.verts.clear();
  arena.tanframes.clear();
  if (P.num_batches > 0) {
    if (transform_all_batches(P.batches, P.num_batches, P.mvp, has_blend,
                              arena.verts, arena.clip_w_f64,
                              arena.vert_offsets,
                              has_tangent ? &arena.tanframes : nullptr))
      return -1;
  }

  arena.opaque.tile_offsets.clear();
  arena.blend.tile_offsets.clear();
  if (P.num_batches > 0) {
    bin_opaque_color(P.batches, P.num_batches, arena.verts, arena.vert_offsets,
                     dst_w, dst_h, tile_dim, tiles_x, tiles_y,
                     P.probe_owner_idx, arena);
    if (has_blend) {
      bin_blend_color(P.batches, P.num_batches, arena.verts,
                      arena.clip_w_f64.data(), arena.vert_offsets, dst_w, dst_h,
                      tile_dim, tiles_x, tiles_y, P.probe_owner_idx,
                      arena.blend, arena.tanframes);
    }
  }

  Target shared_target{};
  shared_target.width = dst_w;
  shared_target.height = dst_h;
  std::memcpy(shared_target.light, P.light, sizeof(P.light));
  std::memcpy(shared_target.light_color, P.light_color, sizeof(P.light_color));
  shared_target.ambient = P.ambient;
  shared_target.diffuse = P.diffuse;
  shared_target.shadow = P.shadow;
  shared_target.shadow_size = P.shadow_size;
  std::memcpy(shared_target.shadow_matrix, P.shadow_matrix,
              sizeof(P.shadow_matrix));
  shared_target.shadow_bias = P.shadow_bias;
  shared_target.probe = 0;
  shared_target.fog = P.fog;
  shared_target.ao_capsules = P.ao_capsules;
  shared_target.num_ao_capsules = P.num_ao_capsules;
  shared_target.ao_strength = P.ao_strength;
  shared_target.softness = P.softness;
  ToonFrame toon{};
  if (has_toon) {
    if (!mtoon_frame(P.mvp, P.batches, toon))
      return -1;
    if (!arena.tanframes.empty())
      toon.tanframes = arena.tanframes.data();
    toon.spec_aa = P.spec_aa;
    toon.environment = P.environment;
    toon.environment_strength = P.environment_strength;
    shared_target.toon = &toon;
  }

  PreparedFog prep_fog;
  prep_fog.init(P.fog, P.mvp, dst_w, dst_h);

  static thread_local PreparedLights prep_lights;
  if (!prep_lights.init(P.lights, P.probe_owner_idx >= 0 ? 0 : P.num_lights,
                        P.mvp, dst_w, dst_h))
    return -1;

  struct OwnerRange {
    int first;
    int last;
    int owner;
  };
  std::vector<OwnerRange> owner_ranges;
  if (P.out_owner_vis && P.num_owners > 0) {
    std::memset(P.out_owner_vis, 0, size_t(P.num_owners));
    if (has_blend) {
      owner_ranges.reserve(size_t(P.num_batches));
      for (int b = 0; b < P.num_batches; ++b) {
        if (P.batches[b].n_tris > 0 && P.batches[b].owner_idx >= 0) {
          owner_ranges.push_back({P.batches[b].first_id,
                                  P.batches[b].first_id + P.batches[b].n_tris,
                                  P.batches[b].owner_idx});
        }
      }
    }
  }

  std::atomic<int> probe_hit{0};
  const int vis_stride = P.num_owners;
  if (P.out_owner_vis && vis_stride > 0)
    arena.tile_owner_vis.assign(size_t(num_tiles) * size_t(vis_stride), 0);

  struct ColorTileCtx {
    const SceneRenderParams *P;
    const Target *shared_target;
    const PreparedFog *prep_fog;
    const PreparedLights *lights;
    const Vertex *verts;
    const ColorBinning *opaque;
    const ColorBinning *blend;
    const OwnerRange *owner_ranges;
    int num_owner_ranges;
    int dst_w, dst_h, tile_dim, tiles_x, vis_stride;
    bool has_blend;
    bool has_scissor;
    int sx0, sy0, sx1, sy1;
    uint8_t *tile_owner_vis;
    std::atomic<int> *probe_hit;
  };
  const bool has_scissor =
      (P.scissor[0] != 0 || P.scissor[1] != 0 || P.scissor[2] != 0 ||
       P.scissor[3] != 0);
  const int sx0 = has_scissor ? std::clamp(P.scissor[0], 0, P.out_width) : 0;
  const int sy0 = has_scissor ? std::clamp(P.scissor[1], 0, P.out_height) : 0;
  const int sx1 = has_scissor ? std::clamp(P.scissor[2], sx0, P.out_width) : P.out_width;
  const int sy1 = has_scissor ? std::clamp(P.scissor[3], sy0, P.out_height) : P.out_height;

  ColorTileCtx ctx{&P,
                   &shared_target,
                   &prep_fog,
                   prep_lights.count ? &prep_lights : nullptr,
                   arena.verts.data(),
                   &arena.opaque,
                   &arena.blend,
                   owner_ranges.data(),
                   int(owner_ranges.size()),
                   dst_w,
                   dst_h,
                   tile_dim,
                   tiles_x,
                   vis_stride,
                   has_blend,
                   has_scissor,
                   sx0,
                   sy0,
                   sx1,
                   sy1,
                   arena.tile_owner_vis.data(),
                   &probe_hit};

  auto run_tile = [](const ColorTileCtx &c, size_t tid) {
    const auto &P = *c.P;
    const bool is_probe = (P.probe_owner_idx >= 0);
    if (is_probe && c.probe_hit->load(std::memory_order_relaxed))
      return;

    const int tx = int(tid) % c.tiles_x;
    const int ty = int(tid) / c.tiles_x;
    const int tx0 = tx * c.tile_dim;
    const int ty0 = ty * c.tile_dim;
    const int tx1 = std::min(tx0 + c.tile_dim, c.dst_w);
    const int ty1 = std::min(ty0 + c.tile_dim, c.dst_h);
    const int tw = tx1 - tx0;
    const int th = ty1 - ty0;
    const int tpx = tw * th;

    // パネル別タイルシザー: シザー矩形と交差しないタイルは一切ラスタライズしない。
    const int tile_ox0 = tx0 / P.ss;
    const int tile_oy0 = ty0 / P.ss;
    const int tile_ox1 = tx1 / P.ss;
    const int tile_oy1 = ty1 / P.ss;
    if (c.has_scissor &&
        (tile_ox1 <= c.sx0 || tile_ox0 >= c.sx1 || tile_oy1 <= c.sy0 ||
         tile_oy0 >= c.sy1))
      return;
    const int w_ox0 = c.has_scissor ? std::max(tile_ox0, c.sx0) : tile_ox0;
    const int w_oy0 = c.has_scissor ? std::max(tile_oy0, c.sy0) : tile_oy0;
    const int w_ox1 = c.has_scissor ? std::min(tile_ox1, c.sx1) : tile_ox1;
    const int w_oy1 = c.has_scissor ? std::min(tile_oy1, c.sy1) : tile_oy1;

    const uint32_t op_begin =
        c.opaque->tile_offsets.empty() ? 0 : c.opaque->tile_offsets[tid];
    const uint32_t op_end =
        c.opaque->tile_offsets.empty() ? 0 : c.opaque->tile_offsets[tid + 1];
    const uint32_t bl_begin =
        (c.has_blend && !c.blend->tile_offsets.empty())
            ? c.blend->tile_offsets[tid]
            : 0;
    const uint32_t bl_end =
        (c.has_blend && !c.blend->tile_offsets.empty())
            ? c.blend->tile_offsets[tid + 1]
            : 0;

    if (op_begin == op_end && bl_begin == bl_end && !P.fog &&
        !P.out_full_depth && !P.out_full_ids && !P.out_full_rgb) {
      if (is_probe)
        return;
      if (P.out_depth) {
        for (int y = w_oy0; y < w_oy1; ++y)
          std::fill(P.out_depth + y * P.out_width + w_ox0,
                    P.out_depth + y * P.out_width + w_ox1, 1.f);
      }
      if (P.out_hdr) {
        for (int y = w_oy0; y < w_oy1; ++y)
          for (int x = w_ox0; x < w_ox1; ++x)
            std::copy_n(P.background, 3, P.out_hdr + 3 * (y * P.out_width + x));
      }
      if (P.out_rgb_u8) {
        const uint8_t b0 = linear_to_srgb_u8(P.background[0]);
        const uint8_t b1 = linear_to_srgb_u8(P.background[1]);
        const uint8_t b2 = linear_to_srgb_u8(P.background[2]);
        for (int oy = w_oy0; oy < w_oy1; ++oy) {
          uint8_t *row = P.out_rgb_u8 + (oy * P.out_width + w_ox0) * 3;
          for (int ox = w_ox0; ox < w_ox1; ++ox) {
            row[0] = b0;
            row[1] = b1;
            row[2] = b2;
            row += 3;
          }
        }
      }
      return;
    }

    // L1キャッシュ常駐タイルバッファ（ss=2 なら 32x32 = depth 4KB + winner 4KB + id 4KB + rgb 12KB = 24KB）
    alignas(64) static thread_local float tile_depth[64 * 64];
    alignas(64) static thread_local int32_t tile_winner[64 * 64];
    alignas(64) static thread_local int32_t tile_id[64 * 64];
    alignas(64) static thread_local float tile_rgb[64 * 64 * 3];

    const float inf = std::numeric_limits<float>::infinity();
    const float bg0 = is_probe ? 0.f : P.background[0];
    const float bg1 = is_probe ? 0.f : P.background[1];
    const float bg2 = is_probe ? 0.f : P.background[2];

    for (int i = 0; i < tpx; ++i) {
      tile_depth[i] = inf;
      tile_winner[i] = -1;
    }

    // Pass 1: 不透明三角形の超軽量 Depth + Winner Pre-Pass（オーバードロー分のシェーディング完全排除！）
    for (uint32_t k = op_begin; k < op_end; ++k) {
      const uint32_t slot = c.opaque->tile_bins[k];
      const SetupTri &tri = c.opaque->tris[slot];
      raster_tri_prepass_tile(tri, slot, c.verts, *P.batches[tri.batch_idx].mat,
                              tile_depth, tile_winner, tx0, ty0, tw, tx1, ty1,
                              P.batches[tri.batch_idx].uv_time);
    }

    if (P.aov) {
      const int center = (P.ss - 1)/2;
      for(int ly=center;ly<th;ly+=P.ss) {
        const int oy = (ty0 + ly) / P.ss;
        if (c.has_scissor && (oy < c.sy0 || oy >= c.sy1)) continue;
        for(int lx=center;lx<tw;lx+=P.ss) {
          const int ox = (tx0 + lx) / P.ss;
          if (c.has_scissor && (ox < c.sx0 || ox >= c.sx1)) continue;
          const int slot=tile_winner[ly*tw+lx];
          if(slot>=0) capture_surface(P,c.opaque->tris[slot],c.verts,*c.shared_target,tx0+lx,ty0+ly);
        }
      }
      // 不透明面の AOV だけを要求した場合はカラーの計算・解決が不要。
      if (!is_probe && bl_begin == bl_end && !P.out_rgb_u8 && !P.out_hdr &&
          !P.out_depth && !P.out_full_depth && !P.out_full_ids && !P.out_full_rgb &&
          !P.out_owner_vis) return;
    }

    const uint32_t tile_fog_mask =
        P.fog ? c.prep_fog->tile_mask(tx0, ty0, tx1, ty1) : 0u;
    const uint32_t tile_surface_mask =
        (P.fog && c.prep_fog->any_surface)
            ? (c.prep_fog->count <= 32
                   ? (tile_fog_mask & c.prep_fog->surface_mask)
                   : 0xFFFFFFFFu)
            : 0u;

    // タイル内の深度範囲を一度だけ走査し、追加ライトと反射面のタイルカリングに共用する。
    const Reflector *reflectors =
        (!is_probe && P.num_reflectors > 0 && op_begin != op_end)
            ? P.reflectors
            : nullptr;
    LightTile light_tile{c.lights, 0};
    if ((c.lights && (op_begin != op_end || bl_begin != bl_end)) ||
        reflectors) {
      float zmin = inf, zmax = -inf;
      bool open = false;
      int zi = 0;
#if defined(__aarch64__)
      float32x4_t vmin = vdupq_n_f32(inf);
      float32x4_t vmax = vdupq_n_f32(-inf);
      const float32x4_t vinf = vdupq_n_f32(inf);
      const float32x4_t vninf = vdupq_n_f32(-inf);
      uint32x4_t vopen = vdupq_n_u32(0u);
      for (; zi + 4 <= tpx; zi += 4) {
        const float32x4_t dv = vld1q_f32(tile_depth + zi);
        const uint32x4_t is_inf = vceqq_f32(dv, vinf);
        vopen = vorrq_u32(vopen, is_inf);
        vmin = vminq_f32(vmin, vbslq_f32(is_inf, vinf, dv));
        vmax = vmaxq_f32(vmax, vbslq_f32(is_inf, vninf, dv));
      }
      zmin = vminvq_f32(vmin);
      zmax = vmaxvq_f32(vmax);
      open = vmaxvq_u32(vopen) != 0;
#endif
      for (; zi < tpx; ++zi) {
        const float d = tile_depth[zi];
        if (d == inf) {
          open = true;
        } else {
          zmin = std::min(zmin, d);
          zmax = std::max(zmax, d);
        }
      }
      if (reflectors &&
          !reflection_tile_may_hit(reflectors, P.num_reflectors, tx0, ty0, tx1,
                                   ty1, c.dst_w, c.dst_h, zmin, zmax)) {
        reflectors = nullptr;
      }
      if (c.lights && (op_begin != op_end || bl_begin != bl_end)) {
        float lzmin = zmin, lzmax = zmax;
        if (bl_begin != bl_end) {
          // 半透明面は不透明面より手前のどこにでも描かれる。
          lzmin = -1.f;
          if (open)
            lzmax = 1.f;
        }
        if (lzmin <= lzmax)
          light_tile.mask = c.lights->tile_mask(
              tx0, ty0, tx1, ty1, std::max(-1.f, lzmin), std::min(1.f, lzmax));
      }
    }
    const LightTile *tile_lights = light_tile.mask ? &light_tile : nullptr;

    const bool need_tile_id = (bl_begin != bl_end) || (P.out_full_ids != nullptr);
    if (reflectors)
      reflection_begin_tile(tx0, ty0, P.ss);
    const uint8_t vis_flag = (bl_begin == bl_end) ? 3u : 1u;
    uint8_t *vis =
        (c.tile_owner_vis && (op_begin != op_end || bl_begin != bl_end))
            ? (c.tile_owner_vis + tid * size_t(c.vis_stride))
            : nullptr;

    // Pass 2: Deferred Tile Shading + Fog Fusion（同一三角形ラン増分計算 + 任意で MSAA 相当 2x2 面内部共有）
    if (P.pixel_shading && P.ss == 2 && !is_probe) {
      run_pass2_pixel_shading(
          P, *c.shared_target, *c.prep_fog, c.verts, *c.opaque, tile_lights,
          reflectors, tile_surface_mask, tile_fog_mask, c.dst_w, c.dst_h, tx0,
          ty0, tw, th, need_tile_id, vis, vis_flag, bg0, bg1, bg2, tile_depth,
          tile_winner, tile_id, tile_rgb);
    } else if (tile_lights) {
      // 追加ライトは霧より先に面へ足すので、シェード・ライト・霧の三段に分ける。
      alignas(64) static thread_local LightSample tile_samples[64 * 64];
      for (int ly = 0; ly < th; ++ly) {
        const int y = ty0 + ly;
        const int row_off = ly * tw;
        const int64_t cy = int64_t(y) * subpixel + subpixel / 2;
        int32_t prev_slot = -1;
        int64_t e0 = 0, e1 = 0, e2 = 0;
        for (int lx = 0; lx < tw; ++lx) {
          const int i = row_off + lx;
          const int x = tx0 + lx;
          float *dst_px = tile_rgb + 3 * i;
          const int32_t slot = tile_winner[i];
          if (slot >= 0) {
            const SetupTri &tri = c.opaque->tris[slot];
            if (slot == prev_slot) {
              e0 += tri.dx[0];
              e1 += tri.dx[1];
              e2 += tri.dx[2];
            } else {
              prev_slot = slot;
              const Point p0{tri.px[0], tri.py[0]};
              const Point p1{tri.px[1], tri.py[1]};
              const Point p2{tri.px[2], tri.py[2]};
              const Point center{int64_t(x) * subpixel + subpixel / 2, cy};
              e0 = edge(p1, p2, center);
              e1 = edge(p2, p0, center);
              e2 = edge(p0, p1, center);
            }
            if (P.fog) {
              const Vec3 ray = view_ray(*P.fog, x, y, c.dst_w, c.dst_h);
              shade_winner_pixel_edges(tri, c.verts, *P.batches[tri.batch_idx].mat,
                                       *c.shared_target, x, y, tile_depth[i],
                                       e0, e1, e2, tile_surface_mask, &ray,
                                       dst_px, tile_samples + i, tile_lights);
            } else {
              shade_winner_pixel_edges(tri, c.verts, *P.batches[tri.batch_idx].mat,
                                       *c.shared_target, x, y, tile_depth[i],
                                       e0, e1, e2, 0u, nullptr, dst_px,
                                       tile_samples + i, tile_lights);
            }
            if (need_tile_id)
              tile_id[i] = tri.tri_id;
            if (vis && tri.owner_idx >= 0)
              vis[tri.owner_idx] |= vis_flag;
          } else {
            prev_slot = -1;
            dst_px[0] = bg0;
            dst_px[1] = bg1;
            dst_px[2] = bg2;
            if (need_tile_id)
              tile_id[i] = -1;
          }
        }
      }
      add_tile_lights(*tile_lights, c.opaque->tris.data(), P.batches,
                      tile_winner, tile_depth, tile_samples, tile_rgb, tx0,
                      ty0, tw, th, P.ss);
      if (reflectors) {
        for (int ly = 0; ly < th; ++ly) {
          for (int lx = 0; lx < tw; ++lx) {
            const int i = ly * tw + lx;
            if (tile_winner[i] >= 0)
              reflection_shade(reflectors, P.num_reflectors, tx0 + lx, ty0 + ly,
                               c.dst_w, c.dst_h, tile_depth[i], tile_rgb + 3 * i);
          }
        }
      }
      if (P.fog) {
        for (int ly = 0; ly < th; ++ly) {
          const int y = ty0 + ly;
          for (int lx = 0; lx < tw; ++lx) {
            const int i = ly * tw + lx;
            const Vec3 ray = view_ray(*P.fog, tx0 + lx, y, c.dst_w, c.dst_h);
            const double depth = std::min(1.f, tile_depth[i]);
            fog_color_prep(*c.prep_fog, ray, depth, tile_fog_mask,
                           tile_rgb + 3 * i);
          }
        }
      }
    } else if (P.fog) {
      const Fog &fog = *P.fog;
      for (int ly = 0; ly < th; ++ly) {
        const int y = ty0 + ly;
        const int row_off = ly * tw;
        const int64_t cy = int64_t(y) * subpixel + subpixel / 2;
        int32_t prev_slot = -1;
        int64_t e0 = 0, e1 = 0, e2 = 0;
        for (int lx = 0; lx < tw; ++lx) {
          const int i = row_off + lx;
          const int x = tx0 + lx;
          // 旧 view_ray と完全に同じ加算順 (ray_center + nx*ray_x) + ny*ray_y
          const Vec3 ray = view_ray(fog, x, y, c.dst_w, c.dst_h);
          float *dst_px = tile_rgb + 3 * i;
          const int32_t slot = tile_winner[i];
          if (slot >= 0) {
            const SetupTri &tri = c.opaque->tris[slot];
            if (slot == prev_slot) {
              e0 += tri.dx[0];
              e1 += tri.dx[1];
              e2 += tri.dx[2];
            } else {
              prev_slot = slot;
              const Point p0{tri.px[0], tri.py[0]};
              const Point p1{tri.px[1], tri.py[1]};
              const Point p2{tri.px[2], tri.py[2]};
              const Point center{int64_t(x) * subpixel + subpixel / 2, cy};
              e0 = edge(p1, p2, center);
              e1 = edge(p2, p0, center);
              e2 = edge(p0, p1, center);
            }
            shade_winner_pixel_edges(tri, c.verts, *P.batches[tri.batch_idx].mat,
                                     *c.shared_target, x, y, tile_depth[i],
                                     e0, e1, e2, tile_surface_mask, &ray,
                                     dst_px);
            if (reflectors)
              reflection_shade(reflectors, P.num_reflectors, x, y, c.dst_w,
                               c.dst_h, tile_depth[i], dst_px);
            if (need_tile_id)
              tile_id[i] = tri.tri_id;
            if (vis && tri.owner_idx >= 0)
              vis[tri.owner_idx] |= vis_flag;
          } else {
            prev_slot = -1;
            dst_px[0] = bg0;
            dst_px[1] = bg1;
            dst_px[2] = bg2;
            if (need_tile_id)
              tile_id[i] = -1;
          }
          const double depth = std::min(1.f, tile_depth[i]);
          fog_color_prep(*c.prep_fog, ray, depth, tile_fog_mask, dst_px);
        }
      }
    } else {
      for (int ly = 0; ly < th; ++ly) {
        const int y = ty0 + ly;
        const int row_off = ly * tw;
        const int64_t cy = int64_t(y) * subpixel + subpixel / 2;
        int32_t prev_slot = -1;
        int64_t e0 = 0, e1 = 0, e2 = 0;
        for (int lx = 0; lx < tw; ++lx) {
          const int i = row_off + lx;
          const int x = tx0 + lx;
          float *dst_px = tile_rgb + 3 * i;
          const int32_t slot = tile_winner[i];
          if (slot >= 0) {
            const SetupTri &tri = c.opaque->tris[slot];
            if (slot == prev_slot) {
              e0 += tri.dx[0];
              e1 += tri.dx[1];
              e2 += tri.dx[2];
            } else {
              prev_slot = slot;
              const Point p0{tri.px[0], tri.py[0]};
              const Point p1{tri.px[1], tri.py[1]};
              const Point p2{tri.px[2], tri.py[2]};
              const Point center{int64_t(x) * subpixel + subpixel / 2, cy};
              e0 = edge(p1, p2, center);
              e1 = edge(p2, p0, center);
              e2 = edge(p0, p1, center);
            }
            shade_winner_pixel_edges(tri, c.verts, *P.batches[tri.batch_idx].mat,
                                     *c.shared_target, x, y, tile_depth[i],
                                     e0, e1, e2, 0u, nullptr, dst_px);
            if (reflectors)
              reflection_shade(reflectors, P.num_reflectors, x, y,
                               c.dst_w, c.dst_h, tile_depth[i], dst_px);
            if (need_tile_id)
              tile_id[i] = tri.tri_id;
            if (vis && tri.owner_idx >= 0)
              vis[tri.owner_idx] |= vis_flag;
          } else {
            prev_slot = -1;
            dst_px[0] = bg0;
            dst_px[1] = bg1;
            dst_px[2] = bg2;
            if (need_tile_id)
              tile_id[i] = -1;
          }
        }
      }
    }

    // Pass 3: 半透明三角形ラスタライズ（ソート済み順序）
    BlendExposure exposure;
    if (P.layer_exposure && !is_probe && (P.ss > 1 || bl_begin != bl_end)) {
      exposure = {P.layer_exposure, tile_winner};
      for (int i = 0; i < tpx; ++i) {
        const int slot = tile_winner[i];
        tile_winner[i] = slot < 0 ? 0 : c.opaque->tris[slot].batch_idx + 1;
      }
    }
    if (bl_begin != bl_end) {
      for (uint32_t k = bl_begin; k < bl_end; ++k) {
        const SetupTri &tri = c.blend->tris[c.blend->tile_bins[k]];
        raster_tri_color_tile(tri, c.verts, *P.batches[tri.batch_idx].mat,
                              *c.shared_target, tile_rgb, tile_depth, tile_id,
                              tx0, ty0, tw, tx1, ty1, tile_surface_mask,
                              c.prep_fog, tile_fog_mask, tile_lights, P.aov ? &P : nullptr, exposure);
      }
      // 半透明が書き換えた ID から可視オーナーを再スキャン
      if (vis) {
        std::memset(vis, 0, size_t(c.vis_stride));
        int last_id = -1;
        int cached_range = -1;
        for (int i = 0; i < tpx; ++i) {
          const int id = tile_id[i];
          if (id < 0 || id == last_id)
            continue;
          last_id = id;
          if (cached_range >= 0 && id >= c.owner_ranges[cached_range].first &&
              id < c.owner_ranges[cached_range].last) {
            vis[c.owner_ranges[cached_range].owner] = 1;
            continue;
          }
          int lo = 0, hi = c.num_owner_ranges - 1;
          while (lo <= hi) {
            int mid = (lo + hi) >> 1;
            if (id < c.owner_ranges[mid].first)
              hi = mid - 1;
            else if (id >= c.owner_ranges[mid].last)
              lo = mid + 1;
            else {
              cached_range = mid;
              vis[c.owner_ranges[mid].owner] = 1;
              break;
            }
          }
        }
      }
    }

    // Pass 4: Probe モード判定
    if (is_probe) {
      const int ss = P.ss;
      const float thresh = (1.f / 255.f) * float(ss * ss);
      const int oh = th / ss;
      const int ow = tw / ss;
      for (int oy = 0; oy < oh; ++oy) {
        for (int ox = 0; ox < ow; ++ox) {
          float sum = 0.f;
          for (int sy = 0; sy < ss; ++sy) {
            const float *row =
                tile_rgb + ((oy * ss + sy) * tw + ox * ss) * 3;
            for (int sx = 0; sx < ss; ++sx)
              sum += row[3 * sx];
          }
          if (sum >= thresh) {
            c.probe_hit->store(1, std::memory_order_relaxed);
            return;
          }
        }
      }
      return;
    }

    // オプション: フルバッファ書き出し
    if (P.out_full_depth) {
      for (int ly = 0; ly < th; ++ly)
        std::memcpy(P.out_full_depth + (ty0 + ly) * c.dst_w + tx0,
                    tile_depth + ly * tw, size_t(tw) * sizeof(float));
    }
    if (P.out_full_ids) {
      for (int ly = 0; ly < th; ++ly)
        std::memcpy(P.out_full_ids + (ty0 + ly) * c.dst_w + tx0,
                    tile_id + ly * tw, size_t(tw) * sizeof(int32_t));
    }
    if (P.out_full_rgb) {
      for (int ly = 0; ly < th; ++ly)
        std::memcpy(P.out_full_rgb + ((ty0 + ly) * c.dst_w + tx0) * 3,
                    tile_rgb + ly * tw * 3, size_t(tw) * 3 * sizeof(float));
    }

    if (P.out_depth) {
      for (int oy = w_oy0 - tile_oy0; oy < w_oy1 - tile_oy0; ++oy)
        for (int ox = w_ox0 - tile_ox0; ox < w_ox1 - tile_ox0; ++ox) {
          float nearest = 1.f;
          for (int sy = 0; sy < P.ss; ++sy)
            for (int sx = 0; sx < P.ss; ++sx)
              nearest = std::min(
                  nearest, tile_depth[(oy * P.ss + sy) * tw + ox * P.ss + sx]);
          P.out_depth[(tile_oy0 + oy) * P.out_width + tile_ox0 + ox] =
              nearest;
        }
    }
    // HDR と RGB8 の両方を要求した呼び出し元には、それぞれの解決結果を書く。
    if (P.out_hdr) {
      auto resolve_row = [&](float *row, int oy) {
        const int first = oy * P.ss * tw;
        post::resolve(row, tile_rgb + 3 * first, tw, P.ss, P.karis != 0,
                      exposure.gain, exposure.batch ? exposure.batch + first : nullptr);
      };
      if (!c.has_scissor) {
        for (int oy = 0; oy < th / P.ss; ++oy) {
          float *row = P.out_hdr + 3 * ((tile_oy0 + oy) * P.out_width + tile_ox0);
          resolve_row(row, oy);
        }
      } else {
        float tmp_row[64 * 3];
        for (int oy = w_oy0 - tile_oy0; oy < w_oy1 - tile_oy0; ++oy) {
          resolve_row(tmp_row, oy);
          const int ox_lo = w_ox0 - tile_ox0;
          const int ox_cnt = w_ox1 - w_ox0;
          std::memcpy(P.out_hdr + 3 * ((tile_oy0 + oy) * P.out_width + w_ox0),
                      tmp_row + 3 * ox_lo, size_t(ox_cnt) * 3 * sizeof(float));
        }
      }
    }

    // Pass 5: タイル内 Resolve（左結合平均 + 厳密 sRGB LUT）
    if (P.out_rgb_u8) {
      const int ss = P.ss;
      const int oy_lo = w_oy0 - tile_oy0, oy_hi = w_oy1 - tile_oy0;
      const int ox_lo = w_ox0 - tile_ox0, ox_hi = w_ox1 - tile_ox0;
      const int oy_base = tile_oy0;
      const int ox_base = tile_ox0;
      if (ss == 1) {
        for (int oy = oy_lo; oy < oy_hi; ++oy) {
          const float *src = tile_rgb + (oy * tw + ox_lo) * 3;
          uint8_t *dst =
              P.out_rgb_u8 + ((oy_base + oy) * P.out_width + ox_base + ox_lo) * 3;
          for (int ox = ox_lo; ox < ox_hi; ++ox) {
            dst[0] = linear_to_srgb_u8(src[0]);
            dst[1] = linear_to_srgb_u8(src[1]);
            dst[2] = linear_to_srgb_u8(src[2]);
            src += 3;
            dst += 3;
          }
        }
      } else if (ss == 2) {
        for (int oy = oy_lo; oy < oy_hi; ++oy) {
          const float *r0 = tile_rgb + (oy * 2) * tw * 3;
          const float *r1 = r0 + tw * 3;
          uint8_t *dst =
              P.out_rgb_u8 + ((oy_base + oy) * P.out_width + ox_base + ox_lo) * 3;
          for (int ox = ox_lo; ox < ox_hi; ++ox) {
            const int x0c = ox * 6;
            const float v0 = (((r0[x0c + 0] + r0[x0c + 3]) + r1[x0c + 0]) +
                              r1[x0c + 3]) *
                             0.25f;
            const float v1 = (((r0[x0c + 1] + r0[x0c + 4]) + r1[x0c + 1]) +
                              r1[x0c + 4]) *
                             0.25f;
            const float v2 = (((r0[x0c + 2] + r0[x0c + 5]) + r1[x0c + 2]) +
                              r1[x0c + 5]) *
                             0.25f;
            dst[0] = linear_to_srgb_u8(v0);
            dst[1] = linear_to_srgb_u8(v1);
            dst[2] = linear_to_srgb_u8(v2);
            dst += 3;
          }
        }
      } else {
        const float inv_n = 1.f / float(ss * ss);
        for (int oy = oy_lo; oy < oy_hi; ++oy) {
          uint8_t *dst =
              P.out_rgb_u8 + ((oy_base + oy) * P.out_width + ox_base + ox_lo) * 3;
          for (int ox = ox_lo; ox < ox_hi; ++ox) {
            float s0 = 0.f, s1 = 0.f, s2 = 0.f;
            for (int sy = 0; sy < ss; ++sy) {
              const float *row =
                  tile_rgb + ((oy * ss + sy) * tw + ox * ss) * 3;
              for (int sx = 0; sx < ss; ++sx) {
                s0 += row[3 * sx + 0];
                s1 += row[3 * sx + 1];
                s2 += row[3 * sx + 2];
              }
            }
            dst[0] = linear_to_srgb_u8(s0 * inv_n);
            dst[1] = linear_to_srgb_u8(s1 * inv_n);
            dst[2] = linear_to_srgb_u8(s2 * inv_n);
            dst += 3;
          }
        }
      }
    }
  };

#ifdef __APPLE__
  if (num_tiles > 1 && dst_w * dst_h >= 16384) {
    struct RunTileBridge {
      const ColorTileCtx *ctx;
      decltype(run_tile) fn;
    };
    RunTileBridge bridge{&ctx, run_tile};
    raster_apply(size_t(num_tiles),
                     &bridge, [](void *p, size_t tid) {
                       auto *b = static_cast<const RunTileBridge *>(p);
                       b->fn(*b->ctx, tid);
                     });
  } else
#endif
  {
    for (int tid = 0; tid < num_tiles; ++tid)
      run_tile(ctx, size_t(tid));
  }

  if (P.out_owner_vis && vis_stride > 0) {
    for (int t = 0; t < num_tiles; ++t) {
      const uint8_t *tv =
          arena.tile_owner_vis.data() + size_t(t) * size_t(vis_stride);
      for (int o = 0; o < vis_stride; ++o)
        P.out_owner_vis[o] |= tv[o];
    }
  }
  if (P.out_probe_hit)
    *P.out_probe_hit = probe_hit.load(std::memory_order_relaxed);
  return 0;
}

// ============================================================================
// 決定論 半解像度 2 スケール 4x4 インターリーブ GTAO（AovPixel 法線 + 深度を使用）
// ============================================================================
extern "C" int post_gtao(float *hdr, const AovPixel *aov, int width, int height,
                         const double *inv_mvp, float radius_small,
                         float radius_large, float strength,
                         const float *ao_receive_by_batch, int num_batches) {
  if (!hdr || !aov || !inv_mvp || width <= 0 || height <= 0 ||
      !(strength > 0.f))
    return 0;
  try {
    const int hw = (width + 1) / 2;
    const int hh = (height + 1) / 2;
    static thread_local std::vector<float> half_occ;
    half_occ.assign(size_t(hw) * hh, 0.f);
    float *h_occ = half_occ.data();

    // ワールド座標復元ヘルパ（AovPixel.depth はクリップ w = 視線距離）
    auto unproject_aov = [&](int px, int py, double out[3]) -> bool {
      const AovPixel &ap = aov[size_t(py) * width + px];
      if (ap.batch <= 0 || !(ap.depth > 1e-6f))
        return false;
      const double nx = 2.0 * (double(px) + 0.5) / double(width) - 1.0;
      const double ny = 1.0 - 2.0 * (double(py) + 0.5) / double(height);
      // 視点と遠点を通るレイに沿って ap.depth（クリップ w）ぶん進む
      const double w0 =
          inv_mvp[12] * nx + inv_mvp[13] * ny - inv_mvp[14] + inv_mvp[15];
      const double w1 =
          inv_mvp[12] * nx + inv_mvp[13] * ny + inv_mvp[14] + inv_mvp[15];
      if (!(std::abs(w0) > 1e-12) || !(std::abs(w1) > 1e-12))
        return false;
      const double z_ndc =
          std::clamp((1.0 / double(ap.depth) - inv_mvp[12] * nx -
                      inv_mvp[13] * ny - inv_mvp[15]) /
                         (std::abs(inv_mvp[14]) > 1e-12 ? inv_mvp[14] : 1.0),
                     -1.0, 1.0);
      const double iw = 1.0 / (inv_mvp[12] * nx + inv_mvp[13] * ny +
                               inv_mvp[14] * z_ndc + inv_mvp[15]);
      out[0] = (inv_mvp[0] * nx + inv_mvp[1] * ny + inv_mvp[2] * z_ndc +
                inv_mvp[3]) *
               iw;
      out[1] = (inv_mvp[4] * nx + inv_mvp[5] * ny + inv_mvp[6] * z_ndc +
                inv_mvp[7]) *
               iw;
      out[2] = (inv_mvp[8] * nx + inv_mvp[9] * ny + inv_mvp[10] * z_ndc +
                inv_mvp[11]) *
               iw;
      return std::isfinite(out[0]) && std::isfinite(out[1]) &&
             std::isfinite(out[2]);
    };

    const float scales[2] = {
        radius_small > 0.f ? radius_small : 0.15f,
        radius_large > 0.f ? radius_large : 0.60f,
    };
    constexpr double kPi = 3.14159265358979323846;

    post::rows(hh, [&](int y0) {
      for (int hy = y0; hy < std::min(y0 + 8, hh); ++hy) {
        const int py = std::min(hy * 2, height - 1);
        for (int hx = 0; hx < hw; ++hx) {
          const int px = std::min(hx * 2, width - 1);
          const AovPixel &center = aov[size_t(py) * width + px];
          if (center.batch <= 0 || !(center.depth > 1e-6f))
            continue;
          double p0[3];
          if (!unproject_aov(px, py, p0))
            continue;
          const double n0[3] = {double(center.normal[0]),
                                double(center.normal[1]),
                                double(center.normal[2])};
          // 決定論 4x4 インターリーブ回転角
          const double phi_base =
              double(((hx & 3) * 4 + (hy & 3))) * (kPi / 16.0);
          double total_occ = 0.0;
          int valid_scales = 0;
          for (int sc = 0; sc < 2; ++sc) {
            const double rad_m = double(scales[sc]);
            // 画面空間探索半径（画素）
            const double px_rad = std::clamp(
                (rad_m / std::max(0.1, double(center.depth))) * double(height) *
                    0.5,
                2.0, 28.0);
            double sc_occ = 0.0;
            for (int dir = 0; dir < 4; ++dir) {
              const double ang = phi_base + double(dir) * (kPi * 0.25);
              const double dx = std::cos(ang);
              const double dy = std::sin(ang);
              double max_h_pos = 0.0, max_h_neg = 0.0;
              for (int step = 1; step <= 4; ++step) {
                const double frac = double(step) * 0.25;
                const int ox = int(std::llround(dx * px_rad * frac));
                const int oy = int(std::llround(dy * px_rad * frac));
                for (int sign = -1; sign <= 1; sign += 2) {
                  const int sx = std::clamp(px + sign * ox, 0, width - 1);
                  const int sy = std::clamp(py + sign * oy, 0, height - 1);
                  double ps[3];
                  if (!unproject_aov(sx, sy, ps))
                    continue;
                  const double vx = ps[0] - p0[0];
                  const double vy = ps[1] - p0[1];
                  const double vz = ps[2] - p0[2];
                  const double d2 = vx * vx + vy * vy + vz * vz;
                  if (d2 <= 1e-8 || d2 > rad_m * rad_m * 4.0)
                    continue;
                  const double d = std::sqrt(d2);
                  const double h = (vx * n0[0] + vy * n0[1] + vz * n0[2]) / d;
                  const double falloff =
                      std::clamp(1.0 - d / (rad_m * 2.0), 0.0, 1.0);
                  const double contrib = std::max(0.0, h - 0.05) * falloff;
                  if (sign > 0)
                    max_h_pos = std::max(max_h_pos, contrib);
                  else
                    max_h_neg = std::max(max_h_neg, contrib);
                }
              }
              sc_occ += 0.5 * (max_h_pos + max_h_neg);
            }
            total_occ += sc_occ * 0.25;
            ++valid_scales;
          }
          h_occ[size_t(hy) * hw + hx] =
              valid_scales > 0
                  ? float(std::clamp(total_occ / double(valid_scales), 0.0, 1.0))
                  : 0.f;
        }
      }
    });

    // バイラテラルアップサンプルして HDR へ適用（batch 別 ao_receive を尊重）
    const float str = std::clamp(strength, 0.f, 1.f);
    post::rows(height, [&](int y0) {
      for (int y = y0; y < std::min(y0 + 8, height); ++y) {
        for (int x = 0; x < width; ++x) {
          const AovPixel &ap = aov[size_t(y) * width + x];
          if (ap.batch <= 0)
            continue;
          float recv = 1.f;
          if (ao_receive_by_batch && ap.batch - 1 < num_batches)
            recv = std::clamp(ao_receive_by_batch[ap.batch - 1], 0.f, 1.f);
          if (recv <= 0.f)
            continue;
          // 半解像度の標本は偶数画素上。奇数画素だけ左右・上下を補間する。
          const int xmax = std::min((x + 1) / 2, hw - 1);
          const int ymax = std::min((y + 1) / 2, hh - 1);
          const float depth_limit = std::max(0.01f, 0.05f * ap.depth);
          float sum_o = 0.f, sum_w = 0.f;
          for (int hy = y / 2; hy <= ymax; ++hy)
            for (int hx = x / 2; hx <= xmax; ++hx) {
              const auto &q = aov[size_t(2 * hy) * width + 2 * hx];
              const float dz = std::abs(q.depth - ap.depth);
              if (q.batch <= 0 || !(q.depth > 1e-6f) || dz >= depth_limit)
                continue;
              // 直交する床と壁や、奥行きが離れた面の影を混ぜない。
              const float cosine = std::max(0.f, ap.normal[0] * q.normal[0] +
                  ap.normal[1] * q.normal[1] + ap.normal[2] * q.normal[2]);
              const float weight = cosine * cosine * (1.f - dz / depth_limit);
              const float w = weight * weight;
              sum_o += h_occ[size_t(hy) * hw + hx] * w;
              sum_w += w;
            }
          const float occ = sum_w > 0.f ? (sum_o / sum_w) : 0.f;
          const float factor = 1.f - str * recv * occ;
          float *dst = hdr + 3 * (size_t(y) * width + x);
          dst[0] *= factor;
          dst[1] *= factor;
          dst[2] *= factor;
        }
      }
    });
    return 0;
  } catch (const std::bad_alloc &) {
    return -1;
  }
}
