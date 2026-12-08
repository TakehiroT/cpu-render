// C++17 並列スキニング・頂点変換・法線変換・バウンディング計算。
#pragma once
#include "parallel.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

struct SkinJob {
  int n_verts;
  int num_joint_sets;
  int has_normal;
  int has_palette;
  const double *rest_pos;    // n_verts * 3
  const double *rest_normal; // n_verts * 3 or nullptr
  const uint32_t *const *joints;  // num_joint_sets pointers, each n_verts * 4
  const float *const *weights;    // num_joint_sets pointers, each n_verts * 4 (glTF float32)
  const double *palette;     // n_joints * 16 (row-major) or nullptr
  const double *world;       // 16 (row-major)
  double *out_pos;           // n_verts * 3
  double *out_normal;        // n_verts * 3 or nullptr
  const double *rest_tangent;
  double *out_tangent;
  const double *rest_outline_normal; // n_verts * 3 or nullptr
  double *out_outline_normal;        // n_verts * 3 or nullptr
};

extern "C" int skin_layout_matches(size_t bytes, size_t rest, size_t out) {
  return bytes == sizeof(SkinJob) && rest == offsetof(SkinJob, rest_tangent) &&
         out == offsetof(SkinJob, out_tangent);
}

static inline void skin_tangent(const SkinJob &job, const double *m, int i) {
  if (!job.rest_tangent)
    return;
  const double *t = job.rest_tangent + 4 * i;
  double *out = job.out_tangent + 4 * i;
  for (int k = 0; k < 3; ++k)
    out[k] = m[4*k] * t[0] + m[4*k+1] * t[1] + m[4*k+2] * t[2];
  double det = m[0] * (m[5]*m[10] - m[6]*m[9]) +
               m[1] * (m[6]*m[8] - m[4]*m[10]) +
               m[2] * (m[4]*m[9] - m[5]*m[8]);
  out[3] = det < 0 ? -t[3] : t[3];
}

static inline void transform_normal_3x3(const double *m, double nx, double ny,
                                        double nz, double &ox, double &oy,
                                        double &oz) {
  // linear 3x3:
  // [m0 m1 m2]
  // [m4 m5 m6]
  // [m8 m9 m10]
  // 余因子行列 C (C / det = inv(linear)^T):
  const double c00 = m[5] * m[10] - m[6] * m[9];
  const double c01 = m[6] * m[8] - m[4] * m[10];
  const double c02 = m[4] * m[9] - m[5] * m[8];

  const double c10 = m[9] * m[2] - m[10] * m[1];
  const double c11 = m[10] * m[0] - m[8] * m[2];
  const double c12 = m[8] * m[1] - m[9] * m[0];

  const double c20 = m[1] * m[6] - m[2] * m[5];
  const double c21 = m[2] * m[4] - m[0] * m[6];
  const double c22 = m[0] * m[5] - m[1] * m[4];

  const double det = m[0] * c00 + m[1] * c01 + m[2] * c02;

  double rx = c00 * nx + c01 * ny + c02 * nz;
  double ry = c10 * nx + c11 * ny + c12 * nz;
  double rz = c20 * nx + c21 * ny + c22 * nz;

  if (std::abs(det) > 1e-30) {
    const double inv_det = 1.0 / det;
    rx *= inv_det;
    ry *= inv_det;
    rz *= inv_det;
  } else if (det < 0.0) {
    rx = -rx;
    ry = -ry;
    rz = -rz;
  }

  const double len = std::sqrt(rx * rx + ry * ry + rz * rz);
  const double inv_len = 1.0 / (len > 1e-15 ? len : 1e-15);
  ox = rx * inv_len;
  oy = ry * inv_len;
  oz = rz * inv_len;
}

static void skin_job_range(const SkinJob &job, int start, int end) {
  const double *rp = job.rest_pos;
  const double *rn = job.rest_normal;
  double *op = job.out_pos;
  double *on = job.out_normal;
  const double *ron = job.rest_outline_normal;
  double *oon = job.out_outline_normal;
  const bool do_normal = job.has_normal && rn && on;
  const bool do_outline_normal = ron && oon;

  if (!job.has_palette || job.num_joint_sets == 0) {
    const double *w = job.world;
    // 固定行列の余因子行列はループ外で一度だけ計算する。
    double c00 = 0, c01 = 0, c02 = 0, c10 = 0, c11 = 0, c12 = 0, c20 = 0,
           c21 = 0, c22 = 0;
    if (do_normal || do_outline_normal) {
      c00 = w[5] * w[10] - w[6] * w[9];
      c01 = w[6] * w[8] - w[4] * w[10];
      c02 = w[4] * w[9] - w[5] * w[8];
      c10 = w[9] * w[2] - w[10] * w[1];
      c11 = w[10] * w[0] - w[8] * w[2];
      c12 = w[8] * w[1] - w[9] * w[0];
      c20 = w[1] * w[6] - w[2] * w[5];
      c21 = w[2] * w[4] - w[0] * w[6];
      c22 = w[0] * w[5] - w[1] * w[4];
      const double det = w[0] * c00 + w[1] * c01 + w[2] * c02;
      if (std::abs(det) > 1e-30) {
        const double inv_det = 1.0 / det;
        c00 *= inv_det; c01 *= inv_det; c02 *= inv_det;
        c10 *= inv_det; c11 *= inv_det; c12 *= inv_det;
        c20 *= inv_det; c21 *= inv_det; c22 *= inv_det;
      } else if (det < 0.0) {
        c00 = -c00; c01 = -c01; c02 = -c02;
        c10 = -c10; c11 = -c11; c12 = -c12;
        c20 = -c20; c21 = -c21; c22 = -c22;
      }
    }
    for (int i = start; i < end; ++i) {
      const double px = rp[3 * i + 0];
      const double py = rp[3 * i + 1];
      const double pz = rp[3 * i + 2];
      skin_tangent(job, w, i);
      op[3 * i + 0] = w[0] * px + w[1] * py + w[2] * pz + w[3];
      op[3 * i + 1] = w[4] * px + w[5] * py + w[6] * pz + w[7];
      op[3 * i + 2] = w[8] * px + w[9] * py + w[10] * pz + w[11];
      if (do_normal) {
        const double nx = rn[3 * i + 0];
        const double ny = rn[3 * i + 1];
        const double nz = rn[3 * i + 2];
        const double rx = c00 * nx + c01 * ny + c02 * nz;
        const double ry = c10 * nx + c11 * ny + c12 * nz;
        const double rz = c20 * nx + c21 * ny + c22 * nz;
        const double len = std::sqrt(rx * rx + ry * ry + rz * rz);
        const double inv_len = 1.0 / (len > 1e-15 ? len : 1e-15);
        on[3 * i + 0] = rx * inv_len;
        on[3 * i + 1] = ry * inv_len;
        on[3 * i + 2] = rz * inv_len;
      }
      if (do_outline_normal) {
        const double nx = ron[3 * i + 0];
        const double ny = ron[3 * i + 1];
        const double nz = ron[3 * i + 2];
        const double rx = c00 * nx + c01 * ny + c02 * nz;
        const double ry = c10 * nx + c11 * ny + c12 * nz;
        const double rz = c20 * nx + c21 * ny + c22 * nz;
        const double len = std::sqrt(rx * rx + ry * ry + rz * rz);
        const double inv_len = 1.0 / (len > 1e-15 ? len : 1e-15);
        oon[3 * i + 0] = rx * inv_len;
        oon[3 * i + 1] = ry * inv_len;
        oon[3 * i + 2] = rz * inv_len;
      }
    }
    return;
  }

  const double *pal = job.palette;
  const double *world = job.world;
  const int nsets = job.num_joint_sets;

  if (nsets == 1) {
    // 最頻出パス（JOINTS_0 / WEIGHTS_0 のみ）
    const uint32_t *j0 = job.joints[0];
    const float *w0 = job.weights[0];
    for (int i = start; i < end; ++i) {
      const uint32_t *ji = j0 + 4 * i;
      const float *wi = w0 + 4 * i;
      double m[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
      const float sum4 = ((wi[0] + wi[1]) + wi[2]) + wi[3];
      const double total = double(sum4);
      for (int k = 0; k < 4; ++k) {
        const double wk = double(wi[k]);
        if (wk == 0.0)
          continue;
        const double *p = pal + 16 * size_t(ji[k]);
        for (int c = 0; c < 12; ++c)
          m[c] += p[c] * wk;
      }
      const double *mat = m;
      if (total > 0.0) {
        for (int c = 0; c < 12; ++c)
          m[c] /= total;
      } else {
        mat = world;
      }
      const double px = rp[3 * i + 0];
      const double py = rp[3 * i + 1];
      const double pz = rp[3 * i + 2];
      skin_tangent(job, mat, i);
      op[3 * i + 0] = mat[0] * px + mat[1] * py + mat[2] * pz + mat[3];
      op[3 * i + 1] = mat[4] * px + mat[5] * py + mat[6] * pz + mat[7];
      op[3 * i + 2] = mat[8] * px + mat[9] * py + mat[10] * pz + mat[11];
      if (do_normal) {
        transform_normal_3x3(mat, rn[3 * i + 0], rn[3 * i + 1], rn[3 * i + 2],
                             on[3 * i + 0], on[3 * i + 1], on[3 * i + 2]);
      }
      if (do_outline_normal) {
        transform_normal_3x3(mat, ron[3 * i + 0], ron[3 * i + 1],
                             ron[3 * i + 2], oon[3 * i + 0], oon[3 * i + 1],
                             oon[3 * i + 2]);
      }
    }
    return;
  }

  for (int i = start; i < end; ++i) {
    double m[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    double total = 0.0;
    for (int s = 0; s < nsets; ++s) {
      const uint32_t *ji = job.joints[s] + 4 * i;
      const float *wi = job.weights[s] + 4 * i;
      const float sum4 = ((wi[0] + wi[1]) + wi[2]) + wi[3];
      total += double(sum4);
      for (int k = 0; k < 4; ++k) {
        const double wk = double(wi[k]);
        if (wk == 0.0)
          continue;
        const double *p = pal + 16 * size_t(ji[k]);
        for (int c = 0; c < 12; ++c)
          m[c] += p[c] * wk;
      }
    }
    const double *mat = m;
    if (total > 0.0) {
      for (int c = 0; c < 12; ++c)
        m[c] /= total;
    } else {
      mat = world;
    }
    const double px = rp[3 * i + 0];
    const double py = rp[3 * i + 1];
    const double pz = rp[3 * i + 2];
    skin_tangent(job, mat, i);
    op[3 * i + 0] = mat[0] * px + mat[1] * py + mat[2] * pz + mat[3];
    op[3 * i + 1] = mat[4] * px + mat[5] * py + mat[6] * pz + mat[7];
    op[3 * i + 2] = mat[8] * px + mat[9] * py + mat[10] * pz + mat[11];
    if (do_normal) {
      transform_normal_3x3(mat, rn[3 * i + 0], rn[3 * i + 1], rn[3 * i + 2],
                           on[3 * i + 0], on[3 * i + 1], on[3 * i + 2]);
    }
    if (do_outline_normal) {
      transform_normal_3x3(mat, ron[3 * i + 0], ron[3 * i + 1], ron[3 * i + 2],
                           oon[3 * i + 0], oon[3 * i + 1], oon[3 * i + 2]);
    }
  }
}

struct SkinChunk {
  int job_idx;
  int start;
  int end;
};

struct SkinContext {
  const SkinJob *jobs;
  const SkinChunk *chunks;
};

extern "C" void skin_batch(const SkinJob *jobs, int num_jobs) {
  if (num_jobs <= 0)
    return;
  constexpr int kChunk = 2048;
  std::vector<SkinChunk> chunks;
  chunks.reserve(size_t(num_jobs) * 2);
  int total_verts = 0;
  for (int j = 0; j < num_jobs; ++j) {
    int n = jobs[j].n_verts;
    total_verts += n;
    for (int s = 0; s < n; s += kChunk) {
      chunks.push_back({j, s, std::min(s + kChunk, n)});
    }
  }
#ifdef __APPLE__
  if (total_verts >= 4096 && chunks.size() > 1) {
    SkinContext ctx{jobs, chunks.data()};
    raster_apply(chunks.size(),
                     &ctx, [](void *p, size_t idx) {
                       const auto *c = static_cast<const SkinContext *>(p);
                       const auto &ch = c->chunks[idx];
                       skin_job_range(c->jobs[ch.job_idx], ch.start, ch.end);
                     });
    return;
  }
#endif
  for (const auto &ch : chunks) {
    skin_job_range(jobs[ch.job_idx], ch.start, ch.end);
  }
}

// 複数バッチの place 変換（pos @ linear.T + trans, normal @ inv(linear)）を並列実行
struct PlaceJob {
  int n_verts;
  int identity_linear; // 1 なら pos += world[3,7,11] のみ（法線変換不要）
  const double *in_pos;
  const double *in_normal;
  const double *world;      // 16 row-major
  const double *inv_linear; // 9 row-major (inv(world[:3,:3]))
  double *out_pos;
  double *out_normal;
};

static void place_job_range(const PlaceJob &job, int start, int end) {
  const double *w = job.world;
  const double *ip = job.in_pos;
  double *op = job.out_pos;
  if (job.identity_linear) {
    const double tx = w[3], ty = w[7], tz = w[11];
    for (int i = start; i < end; ++i) {
      op[3 * i + 0] = ip[3 * i + 0] + tx;
      op[3 * i + 1] = ip[3 * i + 1] + ty;
      op[3 * i + 2] = ip[3 * i + 2] + tz;
    }
    return;
  }
  const double *il = job.inv_linear;
  const double *in = job.in_normal;
  double *on = job.out_normal;
  // normal @ inv(linear) => out[j] = sum_i in[i] * inv_linear[i, j]
  for (int i = start; i < end; ++i) {
    const double px = ip[3 * i + 0];
    const double py = ip[3 * i + 1];
    const double pz = ip[3 * i + 2];
    op[3 * i + 0] = w[0] * px + w[1] * py + w[2] * pz + w[3];
    op[3 * i + 1] = w[4] * px + w[5] * py + w[6] * pz + w[7];
    op[3 * i + 2] = w[8] * px + w[9] * py + w[10] * pz + w[11];

    const double nx = in[3 * i + 0];
    const double ny = in[3 * i + 1];
    const double nz = in[3 * i + 2];
    on[3 * i + 0] = nx * il[0] + ny * il[3] + nz * il[6];
    on[3 * i + 1] = nx * il[1] + ny * il[4] + nz * il[7];
    on[3 * i + 2] = nx * il[2] + ny * il[5] + nz * il[8];
  }
}

struct PlaceContext {
  const PlaceJob *jobs;
  const SkinChunk *chunks;
};

extern "C" void place_batch(const PlaceJob *jobs, int num_jobs) {
  if (num_jobs <= 0)
    return;
  constexpr int kChunk = 4096;
  std::vector<SkinChunk> chunks;
  chunks.reserve(size_t(num_jobs) * 2);
  int total_verts = 0;
  for (int j = 0; j < num_jobs; ++j) {
    int n = jobs[j].n_verts;
    total_verts += n;
    for (int s = 0; s < n; s += kChunk) {
      chunks.push_back({j, s, std::min(s + kChunk, n)});
    }
  }
#ifdef __APPLE__
  if (total_verts >= 8192 && chunks.size() > 1) {
    PlaceContext ctx{jobs, chunks.data()};
    raster_apply(chunks.size(),
                     &ctx, [](void *p, size_t idx) {
                       const auto *c = static_cast<const PlaceContext *>(p);
                       const auto &ch = c->chunks[idx];
                       place_job_range(c->jobs[ch.job_idx], ch.start, ch.end);
                     });
    return;
  }
#endif
  for (const auto &ch : chunks) {
    place_job_range(jobs[ch.job_idx], ch.start, ch.end);
  }
}

// シャドウマップ用: 全バッチの pos @ basis.T の min/max を並列計算する
struct BoundsContext {
  const double *const *pos_ptrs;
  const SkinChunk *chunks;
  const double *basis; // 9 row-major (3x3)
  double *chunk_min;   // num_chunks * 3
  double *chunk_max;   // num_chunks * 3
};

extern "C" void compute_projected_bounds(const double *const *pos_ptrs,
                                         const int *counts, int num_batches,
                                         const double *basis, double *out_low,
                                         double *out_high) {
  constexpr int kChunk = 8192;
  std::vector<SkinChunk> chunks;
  chunks.reserve(size_t(num_batches) * 2);
  int total_verts = 0;
  for (int b = 0; b < num_batches; ++b) {
    int n = counts[b];
    total_verts += n;
    for (int s = 0; s < n; s += kChunk)
      chunks.push_back({b, s, std::min(s + kChunk, n)});
  }
  const size_t nc = chunks.size();
  std::vector<double> cmin(nc * 3, std::numeric_limits<double>::infinity());
  std::vector<double> cmax(nc * 3, -std::numeric_limits<double>::infinity());

  auto run_chunk = [&](size_t idx) {
    const auto &ch = chunks[idx];
    const double *p = pos_ptrs[ch.job_idx];
    const double b00 = basis[0], b01 = basis[1], b02 = basis[2];
    const double b10 = basis[3], b11 = basis[4], b12 = basis[5];
    const double b20 = basis[6], b21 = basis[7], b22 = basis[8];
    double lo0 = std::numeric_limits<double>::infinity(), lo1 = lo0, lo2 = lo0;
    double hi0 = -lo0, hi1 = -lo0, hi2 = -lo0;
    for (int i = ch.start; i < ch.end; ++i) {
      const double px = p[3 * i + 0], py = p[3 * i + 1], pz = p[3 * i + 2];
      const double x = px * b00 + py * b01 + pz * b02;
      const double y = px * b10 + py * b11 + pz * b12;
      const double z = px * b20 + py * b21 + pz * b22;
      if (x < lo0) lo0 = x;
      if (x > hi0) hi0 = x;
      if (y < lo1) lo1 = y;
      if (y > hi1) hi1 = y;
      if (z < lo2) lo2 = z;
      if (z > hi2) hi2 = z;
    }
    cmin[3 * idx + 0] = lo0; cmin[3 * idx + 1] = lo1; cmin[3 * idx + 2] = lo2;
    cmax[3 * idx + 0] = hi0; cmax[3 * idx + 1] = hi1; cmax[3 * idx + 2] = hi2;
  };

#ifdef __APPLE__
  if (total_verts >= 16384 && nc > 1) {
    BoundsContext ctx{pos_ptrs, chunks.data(), basis, cmin.data(), cmax.data()};
    raster_apply(nc,
                     &ctx, [](void *ptr, size_t idx) {
                       auto *c = static_cast<BoundsContext *>(ptr);
                       const auto &ch = c->chunks[idx];
                       const double *p = c->pos_ptrs[ch.job_idx];
                       const double *bs = c->basis;
                       const double b00 = bs[0], b01 = bs[1], b02 = bs[2];
                       const double b10 = bs[3], b11 = bs[4], b12 = bs[5];
                       const double b20 = bs[6], b21 = bs[7], b22 = bs[8];
                       double lo0 = std::numeric_limits<double>::infinity(),
                              lo1 = lo0, lo2 = lo0;
                       double hi0 = -lo0, hi1 = -lo0, hi2 = -lo0;
                       for (int i = ch.start; i < ch.end; ++i) {
                         const double px = p[3 * i + 0], py = p[3 * i + 1],
                                      pz = p[3 * i + 2];
                         const double x = px * b00 + py * b01 + pz * b02;
                         const double y = px * b10 + py * b11 + pz * b12;
                         const double z = px * b20 + py * b21 + pz * b22;
                         if (x < lo0) lo0 = x;
                         if (x > hi0) hi0 = x;
                         if (y < lo1) lo1 = y;
                         if (y > hi1) hi1 = y;
                         if (z < lo2) lo2 = z;
                         if (z > hi2) hi2 = z;
                       }
                       c->chunk_min[3 * idx + 0] = lo0;
                       c->chunk_min[3 * idx + 1] = lo1;
                       c->chunk_min[3 * idx + 2] = lo2;
                       c->chunk_max[3 * idx + 0] = hi0;
                       c->chunk_max[3 * idx + 1] = hi1;
                       c->chunk_max[3 * idx + 2] = hi2;
                     });
  } else
#endif
  {
    for (size_t i = 0; i < nc; ++i)
      run_chunk(i);
  }
  for (int k = 0; k < 3; ++k) {
    double lo = std::numeric_limits<double>::infinity();
    double hi = -lo;
    for (size_t i = 0; i < nc; ++i) {
      if (cmin[3 * i + k] < lo) lo = cmin[3 * i + k];
      if (cmax[3 * i + k] > hi) hi = cmax[3 * i + k];
    }
    out_low[k] = lo;
    out_high[k] = hi;
  }
}

// SurfaceDeform バインド: 参照メッシュの三角形重心座標 + 法線オフセットで密着衣装を追従させる。
struct SurfaceBind {
  uint32_t tri;
  float w0, w1, w2, d;
};

static inline void apply_surface_bind_range(double *target_pos,
                                            double *target_normal,
                                            const double *src_pos,
                                            const uint32_t *src_tris,
                                            const SurfaceBind *binds,
                                            int start, int end) {
  for (int i = start; i < end; ++i) {
    const SurfaceBind &b = binds[i];
    const uint32_t i0 = src_tris[3 * size_t(b.tri) + 0];
    const uint32_t i1 = src_tris[3 * size_t(b.tri) + 1];
    const uint32_t i2 = src_tris[3 * size_t(b.tri) + 2];
    const double *p0 = src_pos + 3 * size_t(i0);
    const double *p1 = src_pos + 3 * size_t(i1);
    const double *p2 = src_pos + 3 * size_t(i2);
    const double e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
    const double e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
    const double nx = e1y * e2z - e1z * e2y;
    const double ny = e1z * e2x - e1x * e2z;
    const double nz = e1x * e2y - e1y * e2x;
    const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
    double nhx = 0.0, nhy = 1.0, nhz = 0.0;
    if (len > 1e-15) {
      const double inv = 1.0 / len;
      nhx = nx * inv;
      nhy = ny * inv;
      nhz = nz * inv;
    }
    const double w0 = double(b.w0), w1 = double(b.w1), w2 = double(b.w2);
    const double d = double(b.d);
    target_pos[3 * size_t(i) + 0] = w0 * p0[0] + w1 * p1[0] + w2 * p2[0] + d * nhx;
    target_pos[3 * size_t(i) + 1] = w0 * p0[1] + w1 * p1[1] + w2 * p2[1] + d * nhy;
    target_pos[3 * size_t(i) + 2] = w0 * p0[2] + w1 * p1[2] + w2 * p2[2] + d * nhz;
    if (target_normal) {
      target_normal[3 * size_t(i) + 0] = nhx;
      target_normal[3 * size_t(i) + 1] = nhy;
      target_normal[3 * size_t(i) + 2] = nhz;
    }
  }
}

extern "C" void apply_surface_bind(double *target_pos, double *target_normal,
                                   const double *src_pos,
                                   const uint32_t *src_tris,
                                   const SurfaceBind *binds, int n) {
  if (n <= 0 || !target_pos || !src_pos || !src_tris || !binds)
    return;
#ifdef __APPLE__
  constexpr int kChunk = 2048;
  if (n >= 4096) {
    struct Ctx {
      double *tp, *tn;
      const double *sp;
      const uint32_t *st;
      const SurfaceBind *b;
      int n;
    } ctx{target_pos, target_normal, src_pos, src_tris, binds, n};
    const size_t chunks = size_t((n + kChunk - 1) / kChunk);
    raster_apply(chunks, &ctx, [](void *ptr, size_t idx) {
      const auto &c = *static_cast<const Ctx *>(ptr);
      const int s = int(idx) * kChunk;
      const int e = std::min(s + kChunk, c.n);
      apply_surface_bind_range(c.tp, c.tn, c.sp, c.st, c.b, s, e);
    });
    return;
  }
#endif
  apply_surface_bind_range(target_pos, target_normal, src_pos, src_tris, binds,
                           0, n);
}
