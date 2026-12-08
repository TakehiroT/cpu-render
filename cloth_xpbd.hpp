// 決定論・有界 XPBD クロスソルバ（固定順 8 サブステップ、スキン基準位置からの最大逸脱クランプ、カプセル衝突）。
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct CapsuleCollider {
  double a[3];
  double b[3];
  double r;
};

// 解析カプセル接地 AO: 環境光/IBL のみに乗算する遮蔽係数 [0, 1] を返す。
// ao_receive == 0（顔など）またはカプセル未指定時は常に 1.0 を返す。
static inline float eval_capsule_ao_factor(const CapsuleCollider *caps, int n,
                                           float strength, float ao_receive,
                                           const double p[3],
                                           const double nrm[3]) {
  if (!caps || n <= 0 || !(strength > 0.f) || !(ao_receive > 0.f))
    return 1.f;
  double occ = 0.0;
  for (int i = 0; i < n; ++i) {
    const CapsuleCollider &c = caps[i];
    if (!(c.r > 0.0))
      continue;
    const double abx = c.b[0] - c.a[0];
    const double aby = c.b[1] - c.a[1];
    const double abz = c.b[2] - c.a[2];
    const double ab2 = abx * abx + aby * aby + abz * abz;
    double t = 0.0;
    if (ab2 > 1e-18) {
      const double apx = p[0] - c.a[0];
      const double apy = p[1] - c.a[1];
      const double apz = p[2] - c.a[2];
      t = std::clamp((apx * abx + apy * aby + apz * abz) / ab2, 0.0, 1.0);
    }
    const double qx = c.a[0] + abx * t;
    const double qy = c.a[1] + aby * t;
    const double qz = c.a[2] + abz * t;
    const double dx = qx - p[0], dy = qy - p[1], dz = qz - p[2];
    const double d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < 1e-12) {
      occ += 1.0;
      continue;
    }
    const double d = std::sqrt(d2);
    const double cos_t = (dx * nrm[0] + dy * nrm[1] + dz * nrm[2]) / d;
    if (cos_t > 0.0) {
      const double r2 = c.r * c.r;
      occ += (r2 / std::max(d2, r2)) * cos_t;
    }
  }
  const float k = std::clamp(ao_receive, 0.f, 1.f) *
                  std::clamp(strength, 0.f, 1.f) *
                  float(std::clamp(occ, 0.0, 1.0));
  return 1.f - k;
}

struct ClothEdge {
  uint32_t a;
  uint32_t b;
  double rest_len;
};

extern "C" int capsule_collider_size() { return int(sizeof(CapsuleCollider)); }
extern "C" int cloth_edge_size() { return int(sizeof(ClothEdge)); }

extern "C" int cloth_xpbd_step(double *pos, double *vel,
                               const double *skinned_pos,
                               const float *sim_weight, const ClothEdge *edges,
                               int n_verts, int n_edges,
                               const CapsuleCollider *capsules, int n_capsules,
                               double dt, double gravity_y, double damping,
                               double compliance, double tether_stiffness,
                               double max_deviation, int substeps) {
  if (n_verts <= 0 || !pos || !vel || !skinned_pos || !sim_weight ||
      !(dt > 0.0) || !std::isfinite(dt))
    return -1;
  if (n_edges < 0 || (n_edges > 0 && !edges))
    return -1;
  if (n_capsules < 0 || (n_capsules > 0 && !capsules))
    return -1;

  const int steps = substeps > 0 ? substeps : 8;
  const double h = dt / double(steps);
  const double inv_h = 1.0 / h;
  const double comp = std::max(0.0, compliance);
  const double alpha_tilde = comp * inv_h * inv_h;
  const double damp = std::clamp(1.0 - damping, 0.0, 1.0);
  const double tether = std::clamp(tether_stiffness, 0.0, 1.0);
  const double max_dev = max_deviation > 0.0 ? max_deviation : 0.0;

  static thread_local std::vector<double> prev_pos;
  static thread_local std::vector<double> inv_mass;
  prev_pos.resize(size_t(n_verts) * 3);
  inv_mass.resize(size_t(n_verts));

  for (int i = 0; i < n_verts; ++i) {
    const double w = std::clamp(double(sim_weight[i]), 0.0, 1.0);
    inv_mass[i] = w;
    if (w <= 0.0) {
      pos[3 * i + 0] = skinned_pos[3 * i + 0];
      pos[3 * i + 1] = skinned_pos[3 * i + 1];
      pos[3 * i + 2] = skinned_pos[3 * i + 2];
      vel[3 * i + 0] = 0.0;
      vel[3 * i + 1] = 0.0;
      vel[3 * i + 2] = 0.0;
    }
  }

  for (int s = 0; s < steps; ++s) {
    // 1. 予測ステップ（固定頂点順）
    for (int i = 0; i < n_verts; ++i) {
      const double w = inv_mass[i];
      const size_t i3 = 3 * size_t(i);
      if (w <= 0.0) {
        pos[i3 + 0] = skinned_pos[i3 + 0];
        pos[i3 + 1] = skinned_pos[i3 + 1];
        pos[i3 + 2] = skinned_pos[i3 + 2];
        prev_pos[i3 + 0] = pos[i3 + 0];
        prev_pos[i3 + 1] = pos[i3 + 1];
        prev_pos[i3 + 2] = pos[i3 + 2];
        vel[i3 + 0] = vel[i3 + 1] = vel[i3 + 2] = 0.0;
        continue;
      }
      prev_pos[i3 + 0] = pos[i3 + 0];
      prev_pos[i3 + 1] = pos[i3 + 1];
      prev_pos[i3 + 2] = pos[i3 + 2];
      vel[i3 + 1] += gravity_y * h;
      pos[i3 + 0] += vel[i3 + 0] * h;
      pos[i3 + 1] += vel[i3 + 1] * h;
      pos[i3 + 2] += vel[i3 + 2] * h;
      if (tether > 0.0) {
        const double pull = std::min(1.0, tether * (1.0 - 0.5 * w) * h * 10.0);
        pos[i3 + 0] += (skinned_pos[i3 + 0] - pos[i3 + 0]) * pull;
        pos[i3 + 1] += (skinned_pos[i3 + 1] - pos[i3 + 1]) * pull;
        pos[i3 + 2] += (skinned_pos[i3 + 2] - pos[i3 + 2]) * pull;
      }
    }

    // 2. XPBD 距離拘束（固定エッジ順 Gauss-Seidel）
    for (int e = 0; e < n_edges; ++e) {
      const uint32_t ia = edges[e].a;
      const uint32_t ib = edges[e].b;
      if (ia >= uint32_t(n_verts) || ib >= uint32_t(n_verts))
        continue;
      const double wa = inv_mass[ia];
      const double wb = inv_mass[ib];
      const double wsum = wa + wb;
      if (wsum <= 0.0)
        continue;
      const size_t a3 = 3 * size_t(ia);
      const size_t b3 = 3 * size_t(ib);
      const double dx = pos[b3 + 0] - pos[a3 + 0];
      const double dy = pos[b3 + 1] - pos[a3 + 1];
      const double dz = pos[b3 + 2] - pos[a3 + 2];
      const double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
      if (dist <= 1e-12)
        continue;
      const double C = dist - edges[e].rest_len;
      const double dlambda = -C / (wsum + alpha_tilde);
      const double scale = dlambda / dist;
      const double cx = dx * scale;
      const double cy = dy * scale;
      const double cz = dz * scale;
      if (wa > 0.0) {
        pos[a3 + 0] -= wa * cx;
        pos[a3 + 1] -= wa * cy;
        pos[a3 + 2] -= wa * cz;
      }
      if (wb > 0.0) {
        pos[b3 + 0] += wb * cx;
        pos[b3 + 1] += wb * cy;
        pos[b3 + 2] += wb * cz;
      }
    }

    // 3. カプセル衝突解決（固定頂点・固定カプセル順）
    if (n_capsules > 0) {
      for (int i = 0; i < n_verts; ++i) {
        if (inv_mass[i] <= 0.0)
          continue;
        const size_t i3 = 3 * size_t(i);
        for (int c = 0; c < n_capsules; ++c) {
          const CapsuleCollider &cap = capsules[c];
          if (!(cap.r > 0.0))
            continue;
          const double abx = cap.b[0] - cap.a[0];
          const double aby = cap.b[1] - cap.a[1];
          const double abz = cap.b[2] - cap.a[2];
          const double ab2 = abx * abx + aby * aby + abz * abz;
          double t = 0.0;
          if (ab2 > 1e-18) {
            const double apx = pos[i3 + 0] - cap.a[0];
            const double apy = pos[i3 + 1] - cap.a[1];
            const double apz = pos[i3 + 2] - cap.a[2];
            t = std::clamp((apx * abx + apy * aby + apz * abz) / ab2, 0.0, 1.0);
          }
          const double qx = cap.a[0] + abx * t;
          const double qy = cap.a[1] + aby * t;
          const double qz = cap.a[2] + abz * t;
          const double dx = pos[i3 + 0] - qx;
          const double dy = pos[i3 + 1] - qy;
          const double dz = pos[i3 + 2] - qz;
          const double d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < cap.r * cap.r) {
            const double d = std::sqrt(d2);
            if (d > 1e-12) {
              const double push = cap.r / d;
              pos[i3 + 0] = qx + dx * push;
              pos[i3 + 1] = qy + dy * push;
              pos[i3 + 2] = qz + dz * push;
            } else {
              pos[i3 + 0] = qx;
              pos[i3 + 1] = qy + cap.r;
              pos[i3 + 2] = qz;
            }
          }
        }
      }
    }

    // 4. スキン基準位置からの最大逸脱クランプ（絶対に発散させない）+ 速度更新
    for (int i = 0; i < n_verts; ++i) {
      const double w = inv_mass[i];
      if (w <= 0.0)
        continue;
      const size_t i3 = 3 * size_t(i);
      if (max_dev > 0.0) {
        const double limit = max_dev * w;
        const double ox = pos[i3 + 0] - skinned_pos[i3 + 0];
        const double oy = pos[i3 + 1] - skinned_pos[i3 + 1];
        const double oz = pos[i3 + 2] - skinned_pos[i3 + 2];
        const double olen = std::sqrt(ox * ox + oy * oy + oz * oz);
        if (olen > limit) {
          const double s_clamp = limit / olen;
          pos[i3 + 0] = skinned_pos[i3 + 0] + ox * s_clamp;
          pos[i3 + 1] = skinned_pos[i3 + 1] + oy * s_clamp;
          pos[i3 + 2] = skinned_pos[i3 + 2] + oz * s_clamp;
        }
      }
      vel[i3 + 0] = (pos[i3 + 0] - prev_pos[i3 + 0]) * inv_h * damp;
      vel[i3 + 1] = (pos[i3 + 1] - prev_pos[i3 + 1]) * inv_h * damp;
      vel[i3 + 2] = (pos[i3 + 2] - prev_pos[i3 + 2]) * inv_h * damp;
    }
  }
  return 0;
}
