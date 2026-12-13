// VRMC_materials_mtoon 1.0 の画素シェーディング、UVアニメーション、反転ハル輪郭線。
// 式と評価順は three-vrm の MToonMaterial（mtoon.vert / mtoon.frag）に合わせている。
// tiled_raster.hpp の BatchDesc / SetupTri 定義の後に取り込む。
#pragma once

// 1回の描画で共有する、MToon 1.0 用のカメラ情報と頂点の接線。
constexpr size_t kTangentStride = 8; // 接線3、従接線3、法線マップのUV2
struct ToonFrame {
  const pbr::Map *environment;
  float environment_strength, spec_aa;
  double inv_mvp[16];
  float eye[3];
  float view[9]; // ワールド→ビューの回転（行ごと）
  int ortho;
  const BatchDesc *batches;
  const float *tanframes; // 頂点ごとの接線・従接線・UV。法線マップがなければ nullptr
};

#include "face_look.hpp"

static inline void mtoon_texcoord(const Texture &tex, float &u, float &v) {
  if (!tex.transformed)
    return;
  const float x = u, y = v;
  const float *m = tex.uv_matrix;
  u = m[0] * x + m[1] * y + m[2];
  v = m[3] * x + m[4] * y + m[5];
}

static inline Color mtoon_color(const Texture &tex, float u, float v, UVRotation rotation = {}) {
  mtoon_texcoord(tex, u, v);
  return sample(tex, u, v, rotation);
}

// 色ではない値を持つテクスチャ（法線・幅・マスク）をバイリニアで読む。
static inline Color bilinear_linear(const Texture &tex, float u, float v) {
  const double x = texel_coord(double(u), tex.width, tex.wrap_s);
  const double y = texel_coord(double(v), tex.height, tex.wrap_t);
  const int ix = int(std::floor(x));
  const int iy = int(std::floor(y));
  const float fx = float(x - ix);
  const float fy = float(y - iy);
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
  const float omx = 1.f - fx, omy = 1.f - fy;
  const float w00 = omx * omy, w10 = fx * omy;
  const float w01 = omx * fy, w11 = fx * fy;
  Color res;
#if defined(__aarch64__)
  const float32x4_t v00 = {alpha_lut[p00[0]], alpha_lut[p00[1]], alpha_lut[p00[2]], alpha_lut[p00[3]]};
  const float32x4_t v10 = {alpha_lut[p10[0]], alpha_lut[p10[1]], alpha_lut[p10[2]], alpha_lut[p10[3]]};
  const float32x4_t v01 = {alpha_lut[p01[0]], alpha_lut[p01[1]], alpha_lut[p01[2]], alpha_lut[p01[3]]};
  const float32x4_t v11 = {alpha_lut[p11[0]], alpha_lut[p11[1]], alpha_lut[p11[2]], alpha_lut[p11[3]]};
  // 下の std::fmaf スカラ経路および従来の Clang AArch64 (-ffp-contract=on) と同一の評価順・単一丸めで一致させる。
  float32x4_t acc = vfmaq_n_f32(vmulq_n_f32(v10, w10), v00, w00);
  acc = vfmaq_n_f32(acc, v01, w01);
  acc = vfmaq_n_f32(acc, v11, w11);
  vst1q_f32(res.data(), acc);
#else
  for (int k = 0; k < 4; ++k) {
    float acc = std::fmaf(w00, alpha_lut[p00[k]], w10 * alpha_lut[p10[k]]);
    acc = std::fmaf(w01, alpha_lut[p01[k]], acc);
    res[k] = std::fmaf(w11, alpha_lut[p11[k]], acc);
  }
#endif
  return res;
}

static inline Color sample_linear(const Texture &tex, float u, float v, UVRotation rotation = {}) {
  mtoon_texcoord(tex,u,v);
  return filtered_sample(tex,u,v,bilinear_linear,rotation);
}

// 通常の材質ではu,vはUV。複数UVの材質では三角形内の重心座標からスロットごとのUVを求める。
struct ToonUV { float u, v; };
static inline ToonUV source_uv(const Texture &tex, ToonUV input, int face) {
  if (!tex.face_uv) return input;
  const float *p = tex.face_uv + 6 * size_t(face);
  const float w = 1.f - input.u - input.v;
  return {w * p[0] + input.u * p[2] + input.v * p[4],
          w * p[1] + input.u * p[3] + input.v * p[5]};
}
static inline float mtoon_time(const Material &mat, float time, ToonUV input, int face) {
  if (!mat.uv_mask.pixels || time == 0.f ||
      (mat.uv_scroll[0] == 0.f && mat.uv_scroll[1] == 0.f && mat.uv_rotation == 0.f)) return time;
  const ToonUV mask = source_uv(mat.uv_mask, input, face);
  return time * sample_linear(mat.uv_mask, mask.u, mask.v)[2];
}
static inline UVRotation mtoon_rotation(const Material &mat, float t) {
  if (mat.uv_rotation == 0.f) return {};
  const float phase = mat.uv_rotation * t;
  return {std::cos(phase), std::sin(phase)};
}
static inline ToonUV animate_uv(const Material &mat, float t, ToonUV uv, UVRotation rotation) {
  if (mat.uv_rotation != 0.f) {
    float x = uv.u - .5f, y = uv.v - .5f;
    rotation.apply(x, y);
    uv = {x + .5f, y + .5f};
  }
  return {uv.u + mat.uv_scroll[0]*t, uv.v + mat.uv_scroll[1]*t};
}
static inline float mtoon_base_alpha(const Material &mat, float time, float u, float v, int face) {
  const ToonUV input{u, v};
  const float t = mtoon_time(mat, time, input, face);
  const UVRotation rotation = mtoon_rotation(mat, t);
  ToonUV uv = animate_uv(mat, t, source_uv(mat.base, input, face), rotation);
  mtoon_texcoord(mat.base, uv.u, uv.v);
  return sample_alpha(mat.base, uv.u, uv.v, rotation);
}
struct ToonSurface {
  ToonUV input{}, common{};
  UVRotation rotation{};
  float time = 0.f;
  int face = 0;
  Color base{};
  float alpha = 0.f;
  ToonUV uv(const Material &mat, const Texture &tex) const {
    return tex.face_uv ? animate_uv(mat, time, source_uv(tex, input, face), rotation) : common;
  }
};
static inline Color toon_color(const Material &mat, const Texture &tex, const ToonSurface &surf) {
  const ToonUV uv = surf.uv(mat, tex);
  return mtoon_color(tex, uv.u, uv.v, surf.rotation);
}
static inline Color toon_linear(const Material &mat, const Texture &tex, const ToonSurface &surf) {
  const ToonUV uv = surf.uv(mat, tex);
  return sample_linear(tex, uv.u, uv.v, surf.rotation);
}
static inline ToonSurface mtoon_surface(const Material &mat, float time,
                                        const Vertex &v0, const Vertex &v1,
                                        const Vertex &v2, float w0, float w1,
                                        float w2) {
  ToonSurface s;
  s.input = {w0*v0.uv[0] + w1*v1.uv[0] + w2*v2.uv[0], w0*v0.uv[1] + w1*v1.uv[1] + w2*v2.uv[1]};
  s.face = mat.has_face_uv ? int(v0.color[3]) : 0;
  s.time = mtoon_time(mat, time, s.input, s.face);
  s.rotation = mtoon_rotation(mat, s.time);
  s.common = animate_uv(mat, s.time, s.input, s.rotation);
  s.base = mat.base.pixels ? toon_color(mat, mat.base, s) : Color{1.f, 1.f, 1.f, 1.f};
  s.alpha = std::clamp(s.base[3] * mat.base_factor[3], 0.f, 1.f);
  return s;
}

// MToonとMetallic-Roughnessで同じ接線座標系を使う。
static inline void apply_normal_map(const SetupTri &tri, const Material &mat,
                                    const ToonFrame &tf, float w0, float w1,
                                    float w2, const ToonSurface &surf,
                                    float face, float n[3]) {
  if (mat.normal.pixels && tf.tanframes && tf.batches[tri.batch_idx].tangent) {
    const float *f0 = tf.tanframes + kTangentStride * size_t(tri.vidx[0]);
    const float *f1 = tf.tanframes + kTangentStride * size_t(tri.vidx[1]);
    const float *f2 = tf.tanframes + kTangentStride * size_t(tri.vidx[2]);
    float tb[6];
    for (int k = 0; k < 6; ++k)
      tb[k] = w0 * f0[k] + w1 * f1[k] + w2 * f2[k];
    const float tl = std::sqrt(tb[0] * tb[0] + tb[1] * tb[1] + tb[2] * tb[2]);
    const float bl = std::sqrt(tb[3] * tb[3] + tb[4] * tb[4] + tb[5] * tb[5]);
    if (tl > 1e-12f && bl > 1e-12f) {
      ToonUV uv = surf.uv(mat, mat.normal);
      if (tf.batches[tri.batch_idx].normal_uv)
        uv = animate_uv(mat, surf.time, {w0*f0[6]+w1*f1[6]+w2*f2[6], w0*f0[7]+w1*f1[7]+w2*f2[7]},
                        surf.rotation);
      const Color m = sample_linear(mat.normal, uv.u, uv.v, surf.rotation);
      const float mx = (m[0] * 2.f - 1.f) * mat.normal_scale * face / tl;
      const float my = (m[1] * 2.f - 1.f) * mat.normal_scale * face / bl;
      const float mz = m[2] * 2.f - 1.f;
      for (int k = 0; k < 3; ++k)
        n[k] = tb[k] * mx + tb[3 + k] * my + n[k] * mz;
      const float inv =
          1.f / std::max(1e-9f, std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]));
      n[0] *= inv, n[1] *= inv, n[2] *= inv;
    }
  }
}

#include "v4.hpp"

static inline void shade_mtoon(const SetupTri &tri, const Vertex *verts,
                               const Material &mat, const Target &dst, int x,
                               int y, float depth, float w0, float w1, float w2,
                               ToonSurface surf,
                               uint32_t tile_surface_mask,
                               const Vec3 *precomputed_ray, float out_rgb[3],
                               LightSample *receiver, const LightTile *lights) {
  const ToonFrame &tf = *dst.toon;
  const Vertex &v0 = verts[tri.vidx[0]];
  const Vertex &v1 = verts[tri.vidx[1]];
  const Vertex &v2 = verts[tri.vidx[2]];
  const bool outline = mat.mode == 4;

  float n[3];
  for (int k = 0; k < 3; ++k)
    n[k] = w0 * v0.normal[k] + w1 * v1.normal[k] + w2 * v2.normal[k];
  // 輪郭線は裏面だけを描くが、照明には面の表向きの法線を使う。
  const float face = (!outline && !tri.front) ? -1.f : 1.f;
  {
    const float inv =
        face /
        std::max(1e-9f, std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]));
    n[0] *= inv, n[1] *= inv, n[2] *= inv;
  }
  if (!outline)
    apply_normal_map(tri, mat, tf, w0, w1, w2, surf, face, n);

  float face_position[3]{}, face_weight=0.f;
  if (!outline && (mat.style || mat.face.role==1 || mat.face.role==2)) {
    face_point(tf,dst,x,y,depth,face_position);
    if(mat.face.role==1) face_weight=face_normal(mat.face,face_position,n);
    if(mat.style && mat.face.role==2 && mat.style->role==v4::Eye)
      v4::iris_uv(mat,tf,v4::vec(face_position),v0,v1,v2,surf);
  }

  float lit[3], shade[3];
  for (int ch = 0; ch < 3; ++ch) {
    lit[ch] = surf.base[ch] * mat.base_factor[ch];
    shade[ch] = mat.shade_factor[ch];
  }
  if (mat.shade.pixels) {
    const Color s = toon_color(mat, mat.shade, surf);
    shade[0] *= s[0], shade[1] *= s[1], shade[2] *= s[2];
  }
  float shift = mat.shift;
  if (mat.shift_tex.pixels)
    shift += toon_linear(mat, mat.shift_tex, surf)[0] * mat.shift_tex_scale;
  if (receiver) {
    receiver->shift = shift;
    std::copy_n(shade, 3, receiver->shade);
    receiver->lit = !outline;
    std::copy_n(n, 3, receiver->normal);
    std::copy_n(lit, 3, receiver->albedo);
  }
  const float ndl = std::clamp(
      n[0] * dst.light[0] + n[1] * dst.light[1] + n[2] * dst.light[2], -1.f, 1.f);
  const float low = mat.toony - 1.f;
  float shading =
      std::clamp((ndl + shift - low) / std::max(1e-5f, -2.f * low), 0.f, 1.f);
  const float vis=dst.shadow ? visibility(dst,x,y,depth) : 1.f;
  if (mat.style && !outline && mat.style->role==v4::Skin) {
    const float width=.06f+mat.style->scatter*.34f;
    const float soft=float(v4::smooth(-width,width,ndl+shift));
    shading+=(soft-shading)*mat.style->scatter;
    if (face_weight>0.f) {
      const float face_lit=v4::face_ramp(mat.face,v4::vec(face_position),
                                          v4::vec(dst.light),.055+.075*mat.style->scatter);
      shading+=(face_lit-shading)*mat.style->sdf*face_weight;
    }
  }
  shading *= vis;

  float cap_ao = 1.f;
  if (!outline && dst.ao_capsules && dst.num_ao_capsules > 0 &&
      dst.ao_strength > 0.f && mat.ao_receive > 0.f) {
    const double nx_ndc = 2.0 * (x + 0.5) / dst.width - 1.0;
    const double ny_ndc = 1.0 - 2.0 * (y + 0.5) / dst.height;
    const double *m_inv = tf.inv_mvp;
    const double hw =
        m_inv[12] * nx_ndc + m_inv[13] * ny_ndc + m_inv[14] * depth + m_inv[15];
    if (std::abs(hw) > 1e-12) {
      const double wp[3] = {
          (m_inv[0] * nx_ndc + m_inv[1] * ny_ndc + m_inv[2] * depth + m_inv[3]) / hw,
          (m_inv[4] * nx_ndc + m_inv[5] * ny_ndc + m_inv[6] * depth + m_inv[7]) / hw,
          (m_inv[8] * nx_ndc + m_inv[9] * ny_ndc + m_inv[10] * depth + m_inv[11]) / hw};
      const double dn[3] = {double(n[0]), double(n[1]), double(n[2])};
      cap_ao = eval_capsule_ao_factor(dst.ao_capsules, dst.num_ao_capsules,
                                      dst.ao_strength, mat.ao_receive, wp, dn);
    }
  }

  float col[3];
  for (int ch = 0; ch < 3; ++ch)
    col[ch] = dst.diffuse * dst.light_color[ch] *
                  (shade[ch] + (lit[ch] - shade[ch]) * shading) +
              (dst.ambient * cap_ao) * lit[ch];

  if (dst.fog && tile_surface_mask != 0) {
    const Vec3 ray = precomputed_ray
                         ? *precomputed_ray
                         : view_ray(*dst.fog, x, y, dst.width, dst.height);
    const Vec3 point =
        advance(dst.fog->eye, ray, 1.0 / inverse_distance(*dst.fog, depth));
    const Vec3 extra = shaft_lighting_masked(
        *dst.fog, point, {double(n[0]), double(n[1]), double(n[2])},
        tile_surface_mask);
    for (int ch = 0; ch < 3; ++ch)
      col[ch] += float(lit[ch] * extra[ch]);
  }

  const bool has_rim = mat.rim_color[0] != 0.f || mat.rim_color[1] != 0.f ||
                       mat.rim_color[2] != 0.f;
  if (has_rim || mat.matcap.pixels) {
    float view[3];
    if (tf.ortho) {
      view[0] = tf.view[6], view[1] = tf.view[7], view[2] = tf.view[8];
    } else {
      const double nx = 2.0 * (x + 0.5) / dst.width - 1.0;
      const double ny = 1.0 - 2.0 * (y + 0.5) / dst.height;
      const double *m = tf.inv_mvp;
      const double hw = m[12] * nx + m[13] * ny + m[14] * depth + m[15];
      const double px = (m[0] * nx + m[1] * ny + m[2] * depth + m[3]) / hw;
      const double py = (m[4] * nx + m[5] * ny + m[6] * depth + m[7]) / hw;
      const double pz = (m[8] * nx + m[9] * ny + m[10] * depth + m[11]) / hw;
      const double dx = tf.eye[0] - px, dy = tf.eye[1] - py, dz = tf.eye[2] - pz;
      const double inv = 1.0 / std::max(1e-12, std::sqrt(dx * dx + dy * dy + dz * dz));
      view[0] = float(dx * inv), view[1] = float(dy * inv), view[2] = float(dz * inv);
    }
    float rim[3] = {0.f, 0.f, 0.f};
    if (has_rim) {
      const float vn = view[0] * n[0] + view[1] * n[1] + view[2] * n[2];
      const float f = std::pow(std::clamp(1.f - vn + mat.rim_lift, 0.f, 1.f),
                               mat.rim_power);
      for (int ch = 0; ch < 3; ++ch)
        rim[ch] = mat.rim_color[ch] * f;
    }
    if (mat.matcap.pixels) {
      const float *r = tf.view;
      const float vx = r[0] * view[0] + r[1] * view[1] + r[2] * view[2];
      const float vy = r[3] * view[0] + r[4] * view[1] + r[5] * view[2];
      const float vz = r[6] * view[0] + r[7] * view[1] + r[8] * view[2];
      const float mx = r[0] * n[0] + r[1] * n[1] + r[2] * n[2];
      const float my = r[3] * n[0] + r[4] * n[1] + r[5] * n[2];
      const float mz = r[6] * n[0] + r[7] * n[1] + r[8] * n[2];
      const float xl = std::max(1e-9f, std::sqrt(vz * vz + vx * vx));
      const float ax = vz / xl, az = -vx / xl; // x = normalize(view.z, 0, -view.x)
      // y = cross(view, x)
      const float bx = vy * az, by = vz * ax - vx * az, bz = -vy * ax;
      const float su = .5f + .5f * (ax * mx + az * mz);
      const float sv = .5f - .5f * (bx * mx + by * my + bz * mz);
      const Color c = mtoon_color(mat.matcap, su, sv);
      for (int ch = 0; ch < 3; ++ch)
        rim[ch] += mat.matcap_factor[ch] * c[ch];
    }
    if (mat.rim_tex.pixels) {
      const Color c = toon_color(mat, mat.rim_tex, surf);
      rim[0] *= c[0], rim[1] *= c[1], rim[2] *= c[2];
    }
    for (int ch = 0; ch < 3; ++ch) {
      const float incoming = dst.diffuse * dst.light_color[ch] + dst.ambient;
      col[ch] += (1.f + (incoming - 1.f) * mat.rim_mix) * rim[ch];
    }
  }

  if (mat.emission_factor[0] != 0.f || mat.emission_factor[1] != 0.f ||
      mat.emission_factor[2] != 0.f) {
    const Color e = mat.emission.pixels ? toon_color(mat, mat.emission, surf)
                                        : Color{1.f, 1.f, 1.f, 1.f};
    for (int ch = 0; ch < 3; ++ch)
      col[ch] += mat.emission_factor[ch] * e[ch];
  }
  if(!outline && mat.style) {
    const float w[3]={w0,w1,w2};
    v4::shade(*mat.style,mat,tf,tri,verts,w,dst,v4::vec(face_position),v4::vec(n),
              lit,vis,cap_ao,lights,col);
  }
  if(!outline && mat.face.role==2)
    eye_highlight(mat.face,tf,dst,face_position,col);
  if(!outline && mat.face.role==1 && face_weight>0.f) {
    const float opacity=face_shadow(mat.face,tf,dst,x,y,depth)*face_weight;
    for(int ch=0;ch<3;++ch) {
      const float tint=1.f+opacity*(mat.face.shadow_color[ch]-1.f);
      col[ch]*=tint;
      if(receiver) { receiver->albedo[ch]*=tint; receiver->shade[ch]*=tint; }
    }
  }
  for (int ch = 0; ch < 3; ++ch)
    out_rgb[ch] = outline ? mat.outline_color[ch] *
                                (1.f + (col[ch] - 1.f) * mat.outline_mix)
                          : col[ch];
}

// 輪郭線の頂点を法線方向へ押し出してからクリップ座標にする。
static inline bool mtoon_outline_verts(const BatchDesc &b, const double *m, int start,
                                       int end, Vertex *dst, double *cw) {
  const Material &mat = *b.mat;
  // 透視投影の縦方向の倍率（three.js の projectionMatrix[1].y）。
  const double scale_y = std::sqrt(m[4] * m[4] + m[5] * m[5] + m[6] * m[6]);
  bool bad = false;
  for (int i = start; i < end; ++i) {
    double px = b.pos[3 * i], py = b.pos[3 * i + 1], pz = b.pos[3 * i + 2];
    const double *onrm = b.outline_normal ? b.outline_normal : b.normal;
    const double nx = onrm[3 * i], ny = onrm[3 * i + 1],
                 nz = onrm[3 * i + 2];
    double width = mat.outline_width *
                   (b.outline_width ? double(b.outline_width[i]) : 1.0);
    if (mat.outline_tex.pixels) {
      const int face = mat.has_face_uv ? int(b.color[4*i+3]) : 0;
      const ToonUV input{b.uv[2*i], b.uv[2*i+1]};
      const float t = mtoon_time(mat, b.uv_time, input, face);
      const UVRotation rotation = mtoon_rotation(mat, t);
      const ToonUV uv = animate_uv(mat, t, source_uv(mat.outline_tex, input, face), rotation);
      width *= sample_linear(mat.outline_tex, uv.u, uv.v, rotation)[1];
    }
    if (mat.style && mat.style->fade>0) {
      const double distance=m[12]*px+m[13]*py+m[14]*pz+m[15];
      width /= 1.+mat.style->fade*std::max(0.,distance-1.);
    }
    if (mat.outline_mode == 2)
      width *= (m[12] * px + m[13] * py + m[14] * pz + m[15]) / scale_y;
    width /= std::max(1e-15, std::sqrt(nx * nx + ny * ny + nz * nz));
    px += nx * width, py += ny * width, pz += nz * width;
    const double c3 = m[12] * px + m[13] * py + m[14] * pz + m[15];
    Vertex &v = dst[i];
    v.clip[0] = float(m[0] * px + m[1] * py + m[2] * pz + m[3]);
    v.clip[1] = float(m[4] * px + m[5] * py + m[6] * pz + m[7]);
    // 面と同じ深度で縞にならないよう、わずかに奥へ置く。
    v.clip[2] = float(m[8] * px + m[9] * py + m[10] * pz + m[11] + 1e-6 * c3);
    v.clip[3] = float(c3);
    v.uv[0] = b.uv[2 * i], v.uv[1] = b.uv[2 * i + 1];
    v.normal[0] = float(nx), v.normal[1] = float(ny), v.normal[2] = float(nz);
    for (int k = 0; k < 4; ++k)
      v.color[k] = b.color[4 * i + k];
    if (cw)
      cw[i] = c3;
    for (float f : v.clip)
      bad |= !std::isfinite(f);
    bad |= !std::isfinite(v.uv[0]) || !std::isfinite(v.uv[1]) ||
           !std::isfinite(v.normal[0]) || !std::isfinite(v.normal[1]) ||
           !std::isfinite(v.normal[2]);
  }
  return bad;
}

// 頂点の接線と従接線（cross(N, T) * w）を正規化して並べる。
static inline void mtoon_tangent_frames(const BatchDesc &b, int start, int end,
                                        float *out) {
  for (int i = start; i < end; ++i) {
    float *f = out + kTangentStride * size_t(i);
    f[6] = b.normal_uv ? b.normal_uv[2 * i] : 0.f;
    f[7] = b.normal_uv ? b.normal_uv[2 * i + 1] : 0.f;
    if (!b.tangent) {
      for (int k = 0; k < 6; ++k)
        f[k] = 0.f;
      continue;
    }
    const double *t = b.tangent + 4 * size_t(i);
    const double *n = b.normal + 3 * size_t(i);
    const double tl = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    const double nl = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    const double ti = tl > 1e-30 ? 1.0 / tl : 0.0, ni = nl > 1e-30 ? 1.0 / nl : 0.0;
    const double tx = t[0] * ti, ty = t[1] * ti, tz = t[2] * ti;
    const double nx = n[0] * ni, ny = n[1] * ni, nz = n[2] * ni;
    double bx = (ny * tz - nz * ty) * t[3], by = (nz * tx - nx * tz) * t[3],
           bz = (nx * ty - ny * tx) * t[3];
    const double bl = std::sqrt(bx * bx + by * by + bz * bz);
    const double bi = bl > 1e-30 ? 1.0 / bl : 0.0;
    f[0] = float(tx), f[1] = float(ty), f[2] = float(tz);
    f[3] = float(bx * bi), f[4] = float(by * bi), f[5] = float(bz * bi);
  }
}

// 画面の6面で三角形を切る。接線と法線UVは、位置と同じ交点の比率で補間する。
struct SurfaceClip {
  Vertex vertices[2][12];
  std::array<float, kTangentStride> tangent[2][12];
  int side = 0, size = 3;

  void run(const Vertex &a, const Vertex &b, const Vertex &c, uint8_t planes,
           const float *frames, uint32_t ia, uint32_t ib, uint32_t ic) {
    vertices[0][0] = a; vertices[0][1] = b; vertices[0][2] = c;
    if (frames) {
      const uint32_t ids[] = {ia, ib, ic};
      for (int i = 0; i < 3; ++i)
        std::copy_n(frames + kTangentStride * ids[i], kTangentStride, tangent[0][i].begin());
    }
    for (int plane = 0; plane < 6 && size; ++plane) {
      if (!(planes & (1u << plane))) continue;
      const int next = 1 - side;
      int count = 0;
      for (int i = 0; i < size; ++i) {
        const int prev = (i + size - 1) % size;
        const Vertex &va = vertices[side][prev], &vb = vertices[side][i];
        const double da = distance_to_plane(va, plane), db = distance_to_plane(vb, plane);
        if ((da < 0 && db > 0) || (da > 0 && db < 0)) {
          vertices[next][count] = intersect(va, vb, da, db);
          if (frames) {
            const double t = da / (da - db);
            for (size_t k = 0; k < kTangentStride; ++k) {
              const double x = tangent[side][prev][k], y = tangent[side][i][k];
              tangent[next][count][k] = float(x + (y - x) * t);
            }
          }
          ++count;
        }
        if (db >= 0) {
          vertices[next][count] = vb;
          if (frames) tangent[next][count] = tangent[side][i];
          ++count;
        }
      }
      side = next;
      size = count;
    }
  }

  void append_frames(std::vector<float> &out, bool has_tangents) const {
    if (!has_tangents) {
      out.resize(out.size() + size * kTangentStride, 0.f);
      return;
    }
    for (int i = 0; i < size; ++i)
      out.insert(out.end(), tangent[side][i].begin(), tangent[side][i].end());
  }
};

// 透視または平行投影のMVPから、視点とビュー回転を取り出す。
static inline bool mtoon_frame(const double *mvp, const BatchDesc *batches,
                               ToonFrame &tf) {
  if (!invert4(mvp, tf.inv_mvp))
    return false;
  auto row = [&](int r, double sign, float *out) {
    const double *v = mvp + 4 * r;
    const double len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    for (int k = 0; k < 3; ++k)
      out[k] = float(len > 0 ? sign * v[k] / len : 0.0);
    return len;
  };
  row(0, 1, tf.view);
  row(1, 1, tf.view + 3);
  // クリップのwは視線の奥行き。平行投影ではwがワールド座標に依存しない。
  tf.ortho = !(row(3, -1, tf.view + 6) > 1e-12);
  if (tf.ortho) {
    const float *x = tf.view, *y = tf.view + 3;
    tf.view[6] = x[1] * y[2] - x[2] * y[1];
    tf.view[7] = x[2] * y[0] - x[0] * y[2];
    tf.view[8] = x[0] * y[1] - x[1] * y[0];
    tf.eye[0] = tf.eye[1] = tf.eye[2] = 0.f;
  } else {
    // 視点はビュー空間の原点で、クリップ座標では (0, 0, z, 0) に写る。
    const double *m = tf.inv_mvp;
    for (int k = 0; k < 3; ++k)
      tf.eye[k] = float(m[4 * k + 2] / m[14]);
  }
  tf.batches = batches;
  tf.tanframes = nullptr;
  return true;
}
