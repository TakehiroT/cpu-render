// 同次クリップ、固定小数点の辺関数、深度判定、透視補間を行うCPU描画コア。
#include "parallel.hpp"
#include "fast_png.hpp"
#include "audit_video.hpp"
#include "skin.hpp"
#include "cloth_xpbd.hpp"
#include "meshopt_decode.hpp"
#include "spring_bone.hpp"
#include "tangent.hpp"
#include "srgb_encode.hpp"
#include "volume.hpp"
#include "volume_v3.hpp"
#include "v4_types.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

struct Vertex {
  float clip[4], uv[2], normal[3], color[4];
};
struct MipLevel { const uint8_t *pixels; int width, height; };
struct Texture {
  const uint8_t *pixels;
  int width, height, wrap_s, wrap_t;
  int transformed;
  float uv_matrix[6];
  const float *face_uv; // 面番号ごとの3頂点のUV。複数UVの材質だけが使う。
  float scale[2], angle;
  const MipLevel *mips;
  int mip_count, filter_taps;
};
struct FaceLook {
  float center[3], basis[9], radius[3];
  float normal_strength, highlight_strength, highlight_size;
  int role; // 1: 顔、2: 瞳、3: 髪
  const float *hair_depth;
  int hair_width, hair_height;
  float shadow_offset, shadow_softness, shadow_opacity, shadow_color[3];
  float eye_other[3]; // 同じプリミティブに左右の瞳が入るVRMにも対応する。
};
struct Material {
  Texture base, emission, shade;
  float base_factor[4], emission_factor[3], shade_factor[3], shift, toony,
      cutoff;
  // 0: 拡散照明、1: unlit、2: MToonの明暗色、3: MToon 1.0、4: MToon 1.0 の輪郭線
  int mode, double_sided;
  // 以下は mode 3 / 4 だけが読む。
  Texture normal, shift_tex, matcap, rim_tex, outline_tex, uv_mask;
  float normal_scale, shift_tex_scale, matcap_factor[3], rim_color[3], rim_mix,
      rim_power, rim_lift, outline_color[3], outline_mix, outline_width;
  int outline_mode; // 1: worldCoordinates、2: screenCoordinates
  float uv_scroll[2], uv_rotation;
  int z_write, queue, has_face_uv, mipmapped;
  Texture metal_rough, occlusion;
  float occlusion_strength;
  float metallic, roughness;
  int pbr;
  FaceLook face;
  int layer_order;
  float depth_bias;
  float ao_receive;
  float anisotropy;
  const ToonStyle *style;
  const LightMap *lightmap;
};
struct ToonFrame;
struct Target {
  int width, height;
  float *rgb, *depth;
  int32_t *id;
  float light[3], light_color[3], ambient, diffuse;
  const float *shadow;
  int shadow_size;
  float shadow_matrix[16], shadow_bias;
  int probe;
  const Fog *fog;
  const ToonFrame *toon; // mode 3 / 4 の描画時だけ設定する
  const CapsuleCollider *ao_capsules;
  int num_ao_capsules;
  float ao_strength, softness;
};
using Color = std::array<float, 4>;

static const auto srgb = [] {
  std::array<float, 256> table{};
  for (int i = 0; i < 256; ++i) {
    float v = i / 255.f;
    table[i] = v <= .04045f ? v / 12.92f : std::pow((v + .055f) / 1.055f, 2.4f);
  }
  return table;
}();

static const auto alpha_lut = [] {
  std::array<float, 256> table{};
  for (int i = 0; i < 256; ++i)
    table[i] = i / 255.f;
  return table;
}();

static inline int wrap(int i, int n, int mode) {
  if (mode == 33071)
    return std::clamp(i, 0, n - 1);
  int period = mode == 33648 ? 2 * n : n;
  i = (i % period + period) % period;
  return i < n ? i : period - 1 - i;
}

static inline double texel_coord(double coord, int size, int mode) {
  if (coord >= 0.0 && coord < 1.0)
    return coord * size - 0.5;
  if (mode == 33071)
    coord = std::clamp(coord, 0.0, 1.0);
  else
    coord = std::fmod(coord, mode == 33648 ? 2.0 : 1.0);
  return coord * size - 0.5;
}

static inline Color bilinear_color(const Texture &tex, float u, float v) {
  if (!tex.pixels)
    return {1, 1, 1, 1};
  const double x = texel_coord(double(u), tex.width, tex.wrap_s);
  const double y = texel_coord(double(v), tex.height, tex.wrap_t);
  const int ix = int(std::floor(x));
  const int iy = int(std::floor(y));
  const float fx = float(x - ix);
  const float fy = float(y - iy);
  const float omx = 1.f - fx;
  const float omy = 1.f - fy;
  const float w00 = omx * omy;
  const float w10 = fx * omy;
  const float w01 = omx * fy;
  const float w11 = fx * fy;

  const uint8_t *p00, *p10, *p01, *p11;
  if (ix >= 0 && ix + 1 < tex.width && iy >= 0 && iy + 1 < tex.height) {
    const int row_bytes = 4 * tex.width;
    p00 = tex.pixels + iy * row_bytes + 4 * ix;
    p10 = p00 + 4;
    p01 = p00 + row_bytes;
    p11 = p01 + 4;
  } else {
    const int x0 = wrap(ix, tex.width, tex.wrap_s);
    const int x1 = wrap(ix + 1, tex.width, tex.wrap_s);
    const int y0 = wrap(iy, tex.height, tex.wrap_t) * tex.width;
    const int y1 = wrap(iy + 1, tex.height, tex.wrap_t) * tex.width;
    p00 = tex.pixels + 4 * (y0 + x0);
    p10 = tex.pixels + 4 * (y0 + x1);
    p01 = tex.pixels + 4 * (y1 + x0);
    p11 = tex.pixels + 4 * (y1 + x1);
  }
  Color res{};
#if defined(__aarch64__)
  const float32x4_t v00 = {srgb[p00[0]], srgb[p00[1]], srgb[p00[2]], alpha_lut[p00[3]]};
  const float32x4_t v10 = {srgb[p10[0]], srgb[p10[1]], srgb[p10[2]], alpha_lut[p10[3]]};
  const float32x4_t v01 = {srgb[p01[0]], srgb[p01[1]], srgb[p01[2]], alpha_lut[p01[3]]};
  const float32x4_t v11 = {srgb[p11[0]], srgb[p11[1]], srgb[p11[2]], alpha_lut[p11[3]]};
  // 元コード (acc=0; acc+=w00*v00; acc+=w10*v10; ...) の FMA 順と厳密一致させる。
  float32x4_t acc = vmulq_n_f32(v00, w00);
  acc = vfmaq_n_f32(acc, v10, w10);
  acc = vfmaq_n_f32(acc, v01, w01);
  acc = vfmaq_n_f32(acc, v11, w11);
  vst1q_f32(res.data(), acc);
#else
  for (int k = 0; k < 3; ++k) {
    float acc = 0.f;
    acc += w00 * srgb[p00[k]];
    acc += w10 * srgb[p10[k]];
    acc += w01 * srgb[p01[k]];
    acc += w11 * srgb[p11[k]];
    res[k] = acc;
  }
  float a = 0.f;
  a += w00 * alpha_lut[p00[3]];
  a += w10 * alpha_lut[p10[3]];
  a += w01 * alpha_lut[p01[3]];
  a += w11 * alpha_lut[p11[3]];
  res[3] = a;
#endif
  return res;
}

static inline float bilinear_alpha(const Texture &tex, float u, float v) {
  if (!tex.pixels)
    return 1.f;
  const double x = texel_coord(double(u), tex.width, tex.wrap_s);
  const double y = texel_coord(double(v), tex.height, tex.wrap_t);
  const int ix = int(std::floor(x));
  const int iy = int(std::floor(y));
  const float fx = float(x - ix);
  const float fy = float(y - iy);
  const float omx = 1.f - fx;
  const float omy = 1.f - fy;
  const float w00 = omx * omy;
  const float w10 = fx * omy;
  const float w01 = omx * fy;
  const float w11 = fx * fy;

  const uint8_t *p00, *p10, *p01, *p11;
  if (ix >= 0 && ix + 1 < tex.width && iy >= 0 && iy + 1 < tex.height) {
    const int row_bytes = 4 * tex.width;
    p00 = tex.pixels + iy * row_bytes + 4 * ix;
    p10 = p00 + 4;
    p01 = p00 + row_bytes;
    p11 = p01 + 4;
  } else {
    const int x0 = wrap(ix, tex.width, tex.wrap_s);
    const int x1 = wrap(ix + 1, tex.width, tex.wrap_s);
    const int y0 = wrap(iy, tex.height, tex.wrap_t) * tex.width;
    const int y1 = wrap(iy + 1, tex.height, tex.wrap_t) * tex.width;
    p00 = tex.pixels + 4 * (y0 + x0);
    p10 = tex.pixels + 4 * (y0 + x1);
    p01 = tex.pixels + 4 * (y1 + x0);
    p11 = tex.pixels + 4 * (y1 + x1);
  }
  float a = 0.f;
  a += w00 * alpha_lut[p00[3]];
  a += w10 * alpha_lut[p10[3]];
  a += w01 * alpha_lut[p01[3]];
  a += w11 * alpha_lut[p11[3]];
  return a;
}

struct TextureGradient { double du[2], dv[2]; int face; };
struct UVRotation {
  float c = 1.f, s = 0.f;
  template <class T> void apply(T &u, T &v) const {
    const T x = c*u + s*v;
    v = c*v - s*u;
    u = x;
  }
};
// 画素シェーダと影パスの深いサンプラー呼び出しだけに勾配を渡す。スコープ外では常にレベル0。
static thread_local const TextureGradient *texture_gradient = nullptr;

static inline float blend_mips(float a, float b, float f) { return a + f * (b - a); }
static inline Color blend_mips(Color a, Color b, float f) {
#if defined(__aarch64__)
  float32x4_t va = vld1q_f32(a.data());
  float32x4_t vb = vld1q_f32(b.data());
  vst1q_f32(a.data(), vfmaq_n_f32(va, vsubq_f32(vb, va), f));
#else
  for (int i = 0; i < 4; ++i) a[i] += f * (b[i] - a[i]);
#endif
  return a;
}
template <typename Sample>
static inline auto filtered_sample(const Texture &tex, float u, float v, Sample sample_level,
                                   UVRotation rotation = {}) {
  if (!tex.mips || !texture_gradient) return sample_level(tex, u, v);
  const auto &gradient = *texture_gradient;
  const bool anisotropic = tex.filter_taps > 1;
  double rho2 = 1., uu = 0., uv = 0., vv = 0.;
  for (int axis = 0; axis < 2; ++axis) {
    double du = gradient.du[axis], dv = gradient.dv[axis];
    if (tex.face_uv) {
      const float *p = tex.face_uv + 6 * size_t(gradient.face);
      const double x = du * (p[2]-p[0]) + dv * (p[4]-p[0]);
      dv = du * (p[3]-p[1]) + dv * (p[5]-p[1]);
      du = x;
    }
    // サンプル中心と同じ順に、面別UV、MToonの回転、KHRの変換を適用する。
    if (anisotropic && (rotation.c != 1.f || rotation.s != 0.f))
      rotation.apply(du, dv);
    if (tex.transformed) {
      const float *m = tex.uv_matrix;
      const double x = m[0]*du + m[1]*dv;
      dv = m[3]*du + m[4]*dv;
      du = x;
    }
    const double tu = du * tex.width, tv = dv * tex.height;
    if (anisotropic) {
      uu += tu * tu;
      uv += tu * tv;
      vv += tv * tv;
    } else {
      // 1タップは従来どおり、画面のX・Y方向の長い方でLODを選ぶ。
      rho2 = std::max(rho2, tu * tu + tv * tv);
    }
  }
  int taps = 1;
  double du_major = 0., dv_major = 0.;
  if (anisotropic && uu + vv > 1.) {
    // テクセル空間の J Jᵀ の固有値は、投影された画素の長軸・短軸の長さの二乗。
    const double gap = std::sqrt((uu-vv)*(uu-vv) + 4.*uv*uv);
    rho2 = .5 * (uu + vv + gap);
    const double minor2 = std::max(1., .5 * (uu + vv - gap));
    if (rho2 > 2.25 * minor2) {
      // 長軸の固有ベクトル。対角行列でもゼロにならない方を正規化する。
      const double x = uu >= vv ? rho2 - vv : uv;
      const double y = uu >= vv ? uv : rho2 - uu;
      const double scale = std::sqrt(rho2 / (x*x + y*y));
      du_major = x * scale / tex.width;
      dv_major = y * scale / tex.height;
      taps = int(std::min(double(tex.filter_taps), std::ceil(std::sqrt(rho2/minor2))));
      rho2 = std::max(minor2, rho2 / (taps*taps));
    }
  }
  if (rho2 <= 1.0 && taps == 1) return sample_level(tex,u,v);
  const double lod = std::min(double(tex.mip_count-1), .5*std::log2(rho2));
  const int i = int(lod);
  Texture level = tex;
  auto at = [&](int n) {
    level.pixels = tex.mips[n].pixels; level.width = tex.mips[n].width; level.height = tex.mips[n].height;
    if (taps == 1) return sample_level(level,u,v);
    auto at_tap = [&](int t) {
      const double d = (t+.5)/taps - .5;
      return sample_level(level, float(u+d*du_major), float(v+d*dv_major));
    };
    auto avg = at_tap(0);
    for (int t=1; t<taps; ++t) avg = blend_mips(avg, at_tap(t), 1.f/(t+1));
    return avg;
  };
  const auto a = at(i);
  return i+1 < tex.mip_count ? blend_mips(a,at(i+1),float(lod-i)) : a;
}
static inline Color sample(const Texture &tex, float u, float v, UVRotation rotation = {}) {
  return filtered_sample(tex,u,v,bilinear_color,rotation);
}
static inline float sample_alpha(const Texture &tex, float u, float v, UVRotation rotation = {}) {
  return filtered_sample(tex,u,v,bilinear_alpha,rotation);
}

static inline uint8_t clip_outcode(const Vertex &v) {
  const float w = v.clip[3];
  uint8_t c = 0;
  if (v.clip[0] < -w) c |= 1;
  if (v.clip[0] >  w) c |= 2;
  if (v.clip[1] < -w) c |= 4;
  if (v.clip[1] >  w) c |= 8;
  if (v.clip[2] < -w) c |= 16;
  if (v.clip[2] >  w) c |= 32;
  return c;
}

static inline float distance_to_plane(const Vertex &v, int plane) {
  return v.clip[3] + (plane % 2 == 0 ? v.clip[plane / 2] : -v.clip[plane / 2]);
}

template <size_t N>
static inline void mix_attribute(float (&out)[N], const float (&a)[N],
                                 const float (&b)[N], double t) {
  for (size_t i = 0; i < N; ++i)
    out[i] = float(a[i] + (double(b[i]) - a[i]) * t);
}
static inline Vertex intersect(const Vertex &a, const Vertex &b, double da,
                               double db) {
  double t = da / (da - db);
  Vertex v;
  mix_attribute(v.clip, a.clip, b.clip, t);
  mix_attribute(v.uv, a.uv, b.uv, t);
  mix_attribute(v.normal, a.normal, b.normal, t);
  mix_attribute(v.color, a.color, b.color, t);
  return v;
}

struct Point {
  int64_t x, y;
};
static constexpr int subpixel = 256;
static inline int64_t edge(Point a, Point b, Point p) {
  return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
}
static inline bool top_left(Point a, Point b) {
  return b.y < a.y || (a.y == b.y && b.x > a.x);
}

// 画素のNDCを光源の投影空間に移し、近傍4サンプルの遮蔽を平均する。
static inline float visibility(const Target &dst, int x, int y, float depth) {
  if (!dst.shadow)
    return 1.f;
  const float nx = 2.f * (x + .5f) / dst.width - 1.f;
  const float ny = 1.f - 2.f * (y + .5f) / dst.height;
  const float *m = dst.shadow_matrix;
  const float h0 = m[0] * nx + m[1] * ny + m[2] * depth + m[3];
  const float h1 = m[4] * nx + m[5] * ny + m[6] * depth + m[7];
  const float h2 = m[8] * nx + m[9] * ny + m[10] * depth + m[11];
  const float h3 = m[12] * nx + m[13] * ny + m[14] * depth + m[15];
  if (h3 <= 0.f)
    return 1.f;
  const int size = dst.shadow_size;
  const float sx = (h0 / h3 + 1.f) * size * .5f - .5f;
  const float sy = (1.f - h1 / h3) * size * .5f - .5f;
  if (!(sx >= 0.f && sy >= 0.f && sx < size - 1 && sy < size - 1))
    return 1.f;
  const int ix = int(sx), iy = int(sy);
  const float fx = sx - ix, fy = sy - iy;
  const float z = h2 / h3 - dst.shadow_bias;
  if (dst.softness > 0.f) {
    // PCSS。遮蔽物との距離を調べてから比較フィルタの幅を決める。
    constexpr float disk[12][2] = {
      {.22f,.15f},{-.38f,.1f},{.15f,-.41f},{.07f,.55f},{-.53f,-.27f},{.61f,-.18f},
      {-.38f,.62f},{-.17f,-.76f},{.69f,.49f},{-.88f,.17f},{.48f,-.81f},{-.74f,-.64f}};
    float separation=0.f;
    int count=0;
    const float search = std::min(18.f, .08f*dst.softness);
    for (const auto &o: disk) {
      const int u=std::clamp(int(sx+.5f+o[0]*search), 0, size-1);
      const int v=std::clamp(int(sy+.5f+o[1]*search), 0, size-1);
      const float delta = z - dst.shadow[v*size+u];
      if (delta > dst.shadow_bias) { separation+=delta; ++count; }
    }
    if (count && separation*dst.softness > .4f*count) {
      const float r=std::min(search, separation*dst.softness/count);
      float sum=0;
      for (const auto &o: disk) {
        const float u=std::clamp(sx+o[0]*r,0.f,float(size-1));
        const float v=std::clamp(sy+o[1]*r,0.f,float(size-1));
        const int l=std::min(int(u),size-2), t=std::min(int(v),size-2);
        const float a=u-l, b=v-t;
        const float *q=dst.shadow+t*size+l;
        sum += (1-b)*((1-a)*(z<=q[0])+a*(z<=q[1]))+
               b*((1-a)*(z<=q[size])+a*(z<=q[size+1]));
      }
      return sum/12.f;
    }
  }
  const float *s0 = dst.shadow + iy * size + ix;
  const float *s1 = s0 + size;
  const float omx = 1.f - fx, omy = 1.f - fy;
  float amount = 0.f;
  // 元ループと同じ非FMA加算順を厳密に保持しつつ分岐ミスを排除
  const float w00 = omx * omy;
  const float w10 = fx * omy;
  const float w01 = omx * fy;
  const float w11 = fx * fy;
  amount += (z <= s0[0]) ? w00 : 0.f;
  amount += (z <= s0[1]) ? w10 : 0.f;
  amount += (z <= s1[0]) ? w01 : 0.f;
  amount += (z <= s1[1]) ? w11 : 0.f;
  return amount;
}

#include "grading.hpp"
#include "dof.hpp"
#include "pbr.hpp"
#include "lighting.hpp"
#include "tiled_raster.hpp"
#include "reflection.hpp"
#include "v4_post.hpp"

// 既存単発 draw() API（ユニットテスト・互換呼び出し用、高速化済み）
extern "C" void draw(Target *dst, const Material *mat, const Vertex *vertices,
                     const uint32_t *indices, int count, int first_id,
                     int mirrored) {
  if (!dst->rgb && mat->cutoff == -2.f)
    return;
  const bool mir = mirrored != 0;
  const bool depth_only = (dst->rgb == nullptr);
  const bool fog_has_surface = dst->fog ? fog_has_surface_shafts(*dst->fog) : false;
  const uint8_t probe = uint8_t(dst->probe);

  auto draw_one = [&](const Vertex &a, const Vertex &b, const Vertex &c,
                      int id) {
    Vertex tri_v[3] = {a, b, c};
    SetupTri st;
    if (!setup_triangle(st, tri_v, 0, 1, 2, dst->width, dst->height, *mat, id,
                        0, 0, mir, probe))
      return;
    if (depth_only) {
      raster_tri_depth_tile(st, tri_v, *mat, dst->depth, 0, 0, dst->width,
                            dst->width, dst->height);
    } else {
      raster_tri_color_tile(st, tri_v, *mat, *dst, dst->rgb, dst->depth,
                            dst->id, 0, 0, dst->width, dst->width, dst->height,
                            fog_has_surface ? 0xFFFFFFFFu : 0u);
    }
  };

  for (int t = 0; t < count; ++t) {
    const auto &a = vertices[indices[3 * t]];
    const auto &b = vertices[indices[3 * t + 1]];
    const auto &c = vertices[indices[3 * t + 2]];
    const uint8_t ca = clip_outcode(a);
    const uint8_t cb = clip_outcode(b);
    const uint8_t cc = clip_outcode(c);
    const uint8_t any_out = ca | cb | cc;
    if (any_out == 0) {
      draw_one(a, b, c, first_id + t);
      continue;
    }
    if ((ca & cb & cc) != 0)
      continue;
    Vertex buffers[2][12];
    Vertex *poly = buffers[0], *next = buffers[1];
    poly[0] = a;
    poly[1] = b;
    poly[2] = c;
    int size = 3;
    for (int plane = 0; plane < 6 && size; ++plane) {
      if (!(any_out & (1u << plane)))
        continue;
      int out = 0;
      for (int i = 0; i < size; ++i) {
        const auto &pa = poly[(i + size - 1) % size];
        const auto &pb = poly[i];
        const double da = distance_to_plane(pa, plane);
        const double db = distance_to_plane(pb, plane);
        if ((da < 0 && db > 0) || (da > 0 && db < 0))
          next[out++] = intersect(pa, pb, da, db);
        if (db >= 0)
          next[out++] = pb;
      }
      std::swap(poly, next);
      size = out;
    }
    for (int i = 1; i + 1 < size; ++i)
      draw_one(poly[0], poly[i], poly[i + 1], first_id + t);
  }
}

// 不透明面と背景を一度だけ処理し、その後に各半透明面を固有の深度で合成する。
static void fog_rows(Target *dst, const PreparedFog &prepared, int first, int last) {
  const uint32_t mask = prepared.tile_mask(0, 0, dst->width, dst->height);
  const Fog &fog = *dst->fog;
  const double inv_w = 2.0 / dst->width;
  const double inv_h = 2.0 / dst->height;
  for (int y = first; y < last; ++y) {
    const double ny = 1.0 - (y + 0.5) * inv_h;
    const Vec3 ray_y_base = advance(fog.ray_center, fog.ray_y, ny);
    const int row_base = y * dst->width;
    for (int x = 0; x < dst->width; ++x) {
      const int i = row_base + x;
      const double nx = (x + 0.5) * inv_w - 1.0;
      const Vec3 ray = advance(ray_y_base, fog.ray_x, nx);
      const double depth = std::min(1.f, dst->depth[i]);
      fog_color_prep(prepared, ray, depth, mask, dst->rgb + 3 * i);
    }
  }
}

extern "C" void fog_opaque(Target *dst) {
  if (!dst->rgb || !dst->fog)
    return;
  PreparedFog prepared;
  prepared.init(dst->fog, nullptr, dst->width, dst->height);
#ifdef __APPLE__
  constexpr int rows = 8;
  if (dst->width * dst->height >= 16384 && dst->height > rows) {
    struct Context { Target *target; const PreparedFog &prepared; } ctx{dst, prepared};
    raster_apply((dst->height + rows - 1) / rows,
                     &ctx, [](void *context, size_t index) {
                       const auto &job = *static_cast<Context *>(context);
                       auto *target = job.target;
                       int first = int(index) * rows;
                       fog_rows(target, job.prepared, first,
                                std::min(first + rows, target->height));
                     });
    return;
  }
#endif
  fog_rows(dst, prepared, 0, dst->height);
}

// ============================================================================
// 公開 C API: 並列高速 Resolve（render.py / dance.py 等向け）
// ============================================================================
struct ResolveCtx {
  const float *rgb;
  uint8_t *out;
  int out_w, out_h, ss, src_w;
};

static void resolve_rows(const ResolveCtx &c, int y0, int y1) {
  const int ss = c.ss;
  const int out_w = c.out_w;
  const int src_w = c.src_w;
  if (ss == 1) {
    for (int y = y0; y < y1; ++y) {
      const float *src = c.rgb + y * src_w * 3;
      uint8_t *dst = c.out + y * out_w * 3;
      for (int x = 0; x < out_w; ++x) {
        dst[0] = linear_to_srgb_u8(src[0]);
        dst[1] = linear_to_srgb_u8(src[1]);
        dst[2] = linear_to_srgb_u8(src[2]);
        src += 3;
        dst += 3;
      }
    }
  } else if (ss == 2) {
    for (int y = y0; y < y1; ++y) {
      const float *r0 = c.rgb + (y * 2) * src_w * 3;
      const float *r1 = r0 + src_w * 3;
      uint8_t *dst = c.out + y * out_w * 3;
      for (int x = 0; x < out_w; ++x) {
        const int xc = x * 6;
        dst[0] = linear_to_srgb_u8(
            (((r0[xc + 0] + r0[xc + 3]) + r1[xc + 0]) + r1[xc + 3]) * 0.25f);
        dst[1] = linear_to_srgb_u8(
            (((r0[xc + 1] + r0[xc + 4]) + r1[xc + 1]) + r1[xc + 4]) * 0.25f);
        dst[2] = linear_to_srgb_u8(
            (((r0[xc + 2] + r0[xc + 5]) + r1[xc + 2]) + r1[xc + 5]) * 0.25f);
        dst += 3;
      }
    }
  } else {
    const float inv_n = 1.f / float(ss * ss);
    for (int y = y0; y < y1; ++y) {
      uint8_t *dst = c.out + y * out_w * 3;
      for (int x = 0; x < out_w; ++x) {
        float s0 = 0.f, s1 = 0.f, s2 = 0.f;
        for (int sy = 0; sy < ss; ++sy) {
          const float *row = c.rgb + ((y * ss + sy) * src_w + x * ss) * 3;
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

extern "C" void resolve_rgb(const float *rgb, int out_w, int out_h, int ss,
                            uint8_t *out_u8) {
  ResolveCtx ctx{rgb, out_u8, out_w, out_h, ss, out_w * ss};
#ifdef __APPLE__
  constexpr int rows = 16;
  if (out_w * out_h >= 16384 && out_h > rows) {
    raster_apply((out_h + rows - 1) / rows,
                     &ctx, [](void *p, size_t idx) {
                       const auto &c = *static_cast<const ResolveCtx *>(p);
                       int y0 = int(idx) * rows;
                       resolve_rows(c, y0, std::min(y0 + rows, c.out_h));
                     });
    return;
  }
#endif
  resolve_rows(ctx, 0, out_h);
}

// ============================================================================
// 公開 C API: ShaftShadow.from_depth の C++ 高速実装
// ============================================================================
extern "C" int build_shaft_coverage(const float *depth, int size, double length,
                                    int layers, float *out_coverage,
                                    double *out_first_blocker) {
  if (!depth || !out_coverage || !out_first_blocker || size < 8 ||
      size > 16384 || size % 4 || layers < 2 || layers > 129 ||
      !std::isfinite(length) || length <= 0)
    return 0;
  const int n = size / 4;
  const int plane = n * n;
  const size_t total = size_t(layers) * plane;
  const double dz = length / (layers - 1);
  std::vector<double> counts(total, 0.0);
  double min_dist = std::numeric_limits<double>::infinity();
  bool any = false;

  for (int y = 0; y < size; ++y) {
    const int cy = (y >> 2) * n;
    const float *row = depth + y * size;
    for (int x = 0; x < size; ++x) {
      const float d = row[x];
      if (!std::isfinite(d))
        continue;
      any = true;
      const double dist =
          std::clamp((double(d) + 1.0) * (0.5 * length), 0.0, length);
      if (dist < min_dist)
        min_dist = dist;
      const double z = std::min(dist / dz + 0.5, double(layers - 1));
      const int lo = int(z);
      const double frac = z - lo;
      const int cell = cy + (x >> 2);
      counts[size_t(lo) * plane + cell] += (1.0 - frac);
      const int hi = std::min(lo + 1, layers - 1);
      counts[size_t(hi) * plane + cell] += frac;
    }
  }
  if (!any)
    return 0;

  // 各 (cy, cx) セルについて層方向に累積和を取り / 16
  for (int cell = 0; cell < plane; ++cell) {
    double acc = 0.0;
    for (int l = 0; l < layers; ++l) {
      acc += counts[size_t(l) * plane + cell];
      out_coverage[size_t(l) * plane + cell] = float(acc) / 16.f;
    }
  }
  *out_first_blocker = std::max(0.0, min_dist - 1.5 * dz);
  return 1;
}
