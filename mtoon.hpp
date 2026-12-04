// VRMC_materials_mtoon 1.0 の画素シェーディング、UVアニメーション、反転ハル輪郭線。
// 式と評価順は three-vrm の MToonMaterial（mtoon.vert / mtoon.frag）に合わせている。
// tiled_raster.hpp の BatchDesc / SetupTri 定義の後に取り込む。
#pragma once

// 1回の描画で共有する、MToon 1.0 用のカメラ情報と頂点の接線。
constexpr size_t kTangentStride = 8; // 接線3、従接線3、法線マップのUV2
struct ToonFrame {
  double inv_mvp[16];
  float eye[3];
  float view[9]; // ワールド→ビューの回転（行ごと）
  int ortho;
  const BatchDesc *batches;
  const float *tanframes; // 頂点ごとの接線・従接線・UV。法線マップがなければ nullptr
};

static inline void mtoon_texcoord(const Texture &tex, float &u, float &v) {
  if (!tex.transformed)
    return;
  const float x = u, y = v;
  const float *m = tex.uv_matrix;
  u = m[0] * x + m[1] * y + m[2];
  v = m[3] * x + m[4] * y + m[5];
}

static inline Color mtoon_color(const Texture &tex, float u, float v) {
  mtoon_texcoord(tex, u, v);
  return sample(tex, u, v);
}

// 色ではない値を持つテクスチャ（法線・幅・マスク）をバイリニアで読む。
static inline Color sample_linear(const Texture &tex, float u, float v) {
  mtoon_texcoord(tex, u, v);
  const double x = texel_coord(double(u), tex.width, tex.wrap_s);
  const double y = texel_coord(double(v), tex.height, tex.wrap_t);
  const int ix = int(std::floor(x));
  const int iy = int(std::floor(y));
  const float fx = float(x - ix);
  const float fy = float(y - iy);
  const int x0 = wrap(ix, tex.width, tex.wrap_s);
  const int x1 = wrap(ix + 1, tex.width, tex.wrap_s);
  const int y0 = wrap(iy, tex.height, tex.wrap_t) * tex.width;
  const int y1 = wrap(iy + 1, tex.height, tex.wrap_t) * tex.width;
  const uint8_t *p00 = tex.pixels + 4 * (y0 + x0);
  const uint8_t *p10 = tex.pixels + 4 * (y0 + x1);
  const uint8_t *p01 = tex.pixels + 4 * (y1 + x0);
  const uint8_t *p11 = tex.pixels + 4 * (y1 + x1);
  const float w00 = (1.f - fx) * (1.f - fy), w10 = fx * (1.f - fy);
  const float w01 = (1.f - fx) * fy, w11 = fx * fy;
  Color res;
  for (int k = 0; k < 4; ++k)
    res[k] = w00 * alpha_lut[p00[k]] + w10 * alpha_lut[p10[k]] +
             w01 * alpha_lut[p01[k]] + w11 * alpha_lut[p11[k]];
  return res;
}

// フレーム時刻だけで決まるUVアニメーション（回転→スクロール）とテクスチャ変換。
static inline void mtoon_uv(const Material &mat, float time, float &u, float &v,
                            float mask_u, float mask_v) {
  if (mat.uv_scroll[0] != 0.f || mat.uv_scroll[1] != 0.f || mat.uv_rotation != 0.f) {
    float t = time;
    if (mat.uv_mask.pixels)
      t *= sample_linear(mat.uv_mask, mask_u, mask_v)[2];
    if (mat.uv_rotation != 0.f) {
      const float phase = mat.uv_rotation * t;
      const float c = std::cos(phase), s = std::sin(phase);
      const float x = u - .5f, y = v - .5f;
      u = c * x + s * y + .5f;
      v = c * y - s * x + .5f;
    }
    u += mat.uv_scroll[0] * t;
    v += mat.uv_scroll[1] * t;
  }
}

// MASKの判定に使うアルファ。MToon 1.0 は頂点色を使わない。
static inline float mtoon_base_alpha(const Material &mat, float time, float u, float v) {
  mtoon_uv(mat, time, u, v, u, v);
  mtoon_texcoord(mat.base, u, v);
  return sample_alpha(mat.base, u, v);
}

struct ToonSurface {
  float u, v;
  Color base;
  float alpha;
};

static inline ToonSurface mtoon_surface(const Material &mat, float time,
                                        const Vertex &v0, const Vertex &v1,
                                        const Vertex &v2, float w0, float w1,
                                        float w2) {
  ToonSurface s;
  s.u = w0 * v0.uv[0] + w1 * v1.uv[0] + w2 * v2.uv[0];
  s.v = w0 * v0.uv[1] + w1 * v1.uv[1] + w2 * v2.uv[1];
  mtoon_uv(mat, time, s.u, s.v, s.u, s.v);
  s.base = mat.base.pixels ? mtoon_color(mat.base, s.u, s.v) : Color{1.f, 1.f, 1.f, 1.f};
  s.alpha = std::clamp(s.base[3] * mat.base_factor[3], 0.f, 1.f);
  return s;
}

static inline void shade_mtoon(const SetupTri &tri, const Vertex *verts,
                               const Material &mat, const Target &dst, int x, int y,
                               float depth, float w0, float w1, float w2,
                               const ToonSurface &surf, uint32_t tile_surface_mask,
                               const Vec3 *precomputed_ray, float out_rgb[3],
                               LightSample *receiver = nullptr) {
  const ToonFrame &tf = *dst.toon;
  const Vertex &v0 = verts[tri.vidx[0]];
  const Vertex &v1 = verts[tri.vidx[1]];
  const Vertex &v2 = verts[tri.vidx[2]];
  const bool outline = mat.mode == 4;
  const float u = surf.u, v = surf.v;

  float n[3];
  for (int k = 0; k < 3; ++k)
    n[k] = w0 * v0.normal[k] + w1 * v1.normal[k] + w2 * v2.normal[k];
  // 輪郭線は裏面だけを描くが、照明には面の表向きの法線を使う。
  const float face = (!outline && !tri.front) ? -1.f : 1.f;
  {
    const float inv =
        face / std::max(1e-9f, std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]));
    n[0] *= inv, n[1] *= inv, n[2] *= inv;
  }
  if (!outline && mat.normal.pixels && tf.tanframes &&
      tf.batches[tri.batch_idx].tangent) {
    const float *f0 = tf.tanframes + kTangentStride * size_t(tri.vidx[0]);
    const float *f1 = tf.tanframes + kTangentStride * size_t(tri.vidx[1]);
    const float *f2 = tf.tanframes + kTangentStride * size_t(tri.vidx[2]);
    float tb[6];
    for (int k = 0; k < 6; ++k)
      tb[k] = w0 * f0[k] + w1 * f1[k] + w2 * f2[k];
    const float tl = std::sqrt(tb[0] * tb[0] + tb[1] * tb[1] + tb[2] * tb[2]);
    const float bl = std::sqrt(tb[3] * tb[3] + tb[4] * tb[4] + tb[5] * tb[5]);
    if (tl > 1e-12f && bl > 1e-12f) {
      float nu = u, nv = v;
      const BatchDesc &batch = tf.batches[tri.batch_idx];
      if (batch.normal_uv) {
        nu = w0 * f0[6] + w1 * f1[6] + w2 * f2[6];
        nv = w0 * f0[7] + w1 * f1[7] + w2 * f2[7];
        mtoon_uv(mat, batch.uv_time, nu, nv,
                 w0 * v0.uv[0] + w1 * v1.uv[0] + w2 * v2.uv[0],
                 w0 * v0.uv[1] + w1 * v1.uv[1] + w2 * v2.uv[1]);
      }
      const Color m = sample_linear(mat.normal, nu, nv);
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

  float lit[3], shade[3];
  for (int ch = 0; ch < 3; ++ch) {
    lit[ch] = surf.base[ch] * mat.base_factor[ch];
    shade[ch] = mat.shade_factor[ch];
  }
  if (receiver) {
    receiver->lit = !outline;
    std::copy_n(n, 3, receiver->normal);
    std::copy_n(lit, 3, receiver->albedo);
  }
  if (mat.shade.pixels) {
    const Color s = mtoon_color(mat.shade, u, v);
    shade[0] *= s[0], shade[1] *= s[1], shade[2] *= s[2];
  }
  float shift = mat.shift;
  if (mat.shift_tex.pixels)
    shift += sample_linear(mat.shift_tex, u, v)[0] * mat.shift_tex_scale;
  const float ndl = std::clamp(
      n[0] * dst.light[0] + n[1] * dst.light[1] + n[2] * dst.light[2], -1.f, 1.f);
  const float low = mat.toony - 1.f;
  float shading =
      std::clamp((ndl + shift - low) / std::max(1e-5f, -2.f * low), 0.f, 1.f);
  if (dst.shadow)
    shading *= visibility(dst, x, y, depth);

  float col[3];
  for (int ch = 0; ch < 3; ++ch)
    col[ch] = dst.diffuse * dst.light_color[ch] *
                  (shade[ch] + (lit[ch] - shade[ch]) * shading) +
              dst.ambient * lit[ch];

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
      const Color c = mtoon_color(mat.rim_tex, u, v);
      rim[0] *= c[0], rim[1] *= c[1], rim[2] *= c[2];
    }
    for (int ch = 0; ch < 3; ++ch) {
      const float incoming = dst.diffuse * dst.light_color[ch] + dst.ambient;
      col[ch] += (1.f + (incoming - 1.f) * mat.rim_mix) * rim[ch];
    }
  }

  if (mat.emission_factor[0] != 0.f || mat.emission_factor[1] != 0.f ||
      mat.emission_factor[2] != 0.f) {
    const Color e = mat.emission.pixels ? mtoon_color(mat.emission, u, v)
                                        : Color{1.f, 1.f, 1.f, 1.f};
    for (int ch = 0; ch < 3; ++ch)
      col[ch] += mat.emission_factor[ch] * e[ch];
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
    const double nx = b.normal[3 * i], ny = b.normal[3 * i + 1],
                 nz = b.normal[3 * i + 2];
    double width = mat.outline_width;
    if (mat.outline_tex.pixels)
      width *= sample_linear(mat.outline_tex,
                             b.uv[2 * i], b.uv[2 * i + 1])[1];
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

// クリップで増えた頂点の接線を、元の三角形の同次クリップ座標での重心から補間する。
static inline void mtoon_clip_tanframes(std::vector<float> &out, const float *frames,
                                        uint32_t i0, uint32_t i1, uint32_t i2,
                                        const Vertex &a, const Vertex &b,
                                        const Vertex &c, const Vertex *poly,
                                        int size) {
  double e1[4], e2[4];
  for (int k = 0; k < 4; ++k) {
    e1[k] = double(b.clip[k]) - a.clip[k];
    e2[k] = double(c.clip[k]) - a.clip[k];
  }
  double a11 = 0, a12 = 0, a22 = 0;
  for (int k = 0; k < 4; ++k) {
    a11 += e1[k] * e1[k];
    a12 += e1[k] * e2[k];
    a22 += e2[k] * e2[k];
  }
  const double det = a11 * a22 - a12 * a12;
  for (int i = 0; i < size; ++i) {
    double wb = 0, wc = 0;
    if (frames && det > 0) {
      double r1 = 0, r2 = 0;
      for (int k = 0; k < 4; ++k) {
        const double d = double(poly[i].clip[k]) - a.clip[k];
        r1 += e1[k] * d;
        r2 += e2[k] * d;
      }
      wb = (r1 * a22 - r2 * a12) / det;
      wc = (r2 * a11 - r1 * a12) / det;
    }
    for (size_t k = 0; k < kTangentStride; ++k)
      out.push_back(frames ? float((1.0 - wb - wc) * frames[kTangentStride * size_t(i0) + k] +
                                   wb * frames[kTangentStride * size_t(i1) + k] +
                                   wc * frames[kTangentStride * size_t(i2) + k])
                           : 0.f);
  }
}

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
