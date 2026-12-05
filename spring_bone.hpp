// VRM SpringBone を固定サブステップ・単一スレッドで逐次積分するベイク用コア。
// 描画経路からは呼ばない。入力が同じなら出力のビット列も同じになるよう、
// 並列化・乱数・時刻・大域状態を使わず、積和の融合(FMA)もこの中では禁止する。
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

// 積分式・状態の並び・出力の意味を変えたら必ず上げる。成果物のアドレスに入る。
constexpr int kSpringPhysicsVersion = 5;
// VRMの剛性・重力・減衰は「60Hzで1回進める」前提の係数なので、刻み幅をこの基準へ正規化する。
constexpr double kSpringReferenceHz = 60.0;

#if defined(__clang__)
#define SPRING_FP_STRICT _Pragma("clang fp contract(off)")
#else
#define SPRING_FP_STRICT
#endif

struct SpringJoint {
  int node;      // 回転を書き出すシミュレーションノード
  int center;    // 慣性の基準にするシミュレーションノード。なければ -1
  int first_collider;
  int num_colliders;
  int iterations;
  double stiffness;
  double gravity_power;
  double drag;
  double hit_radius;
  double gravity_dir[3];
  double rest_t[3];
  double rest_q[4]; // xyzw
  double rest_s[3];
  double tail[3];   // 関節ローカルでの末端位置
};

struct SpringCollider {
  int node;
  int capsule;
  double radius;
  double offset[3];
  double tail[3];
};

struct SpringSim {
  int n_nodes;   // 親が先に来る順
  int n_drivers;
  int n_joints;  // node の昇順
  int n_colliders;
  int substeps;
  int channels;  // 通常は回転4、衣装カプセル使用時は位置補正3を付加
  double fps;
  const int *parent;        // n_nodes。ドライバは -1
  const int *driver;        // n_nodes。ドライバ番号、派生ノードは -1
  const int *joint_of;      // n_nodes。関節番号、関節でなければ -1
  const double *rest_local; // n_nodes * 16 (row-major)
  const SpringJoint *joints;
  const SpringCollider *colliders;
  const int *collider_ids;  // 関節ごとの衝突対象を連結した配列
};

namespace spring {

struct Trs {
  double residual[9]; // 回転を取り除いた線形変換の、対角スケール以外の成分
  bool sheared;
  double t[3];
  double q[4];
  double s[3];
};

static inline void mul_affine(const double *a, const double *b, double *out) {
  SPRING_FP_STRICT
  double r[16];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 4; ++j) {
      r[4 * i + j] = a[4 * i + 0] * b[0 + j] + a[4 * i + 1] * b[4 + j] +
                     a[4 * i + 2] * b[8 + j];
    }
    r[4 * i + 3] += a[4 * i + 3];
  }
  r[12] = 0.0;
  r[13] = 0.0;
  r[14] = 0.0;
  r[15] = 1.0;
  for (int i = 0; i < 16; ++i)
    out[i] = r[i];
}

static inline void point(const double *m, const double *p, double *out) {
  SPRING_FP_STRICT
  const double x = p[0], y = p[1], z = p[2];
  out[0] = m[0] * x + m[1] * y + m[2] * z + m[3];
  out[1] = m[4] * x + m[5] * y + m[6] * z + m[7];
  out[2] = m[8] * x + m[9] * y + m[10] * z + m[11];
}

static inline void direction(const double *m, const double *p, double *out) {
  SPRING_FP_STRICT
  const double x = p[0], y = p[1], z = p[2];
  out[0] = m[0] * x + m[1] * y + m[2] * z;
  out[1] = m[4] * x + m[5] * y + m[6] * z;
  out[2] = m[8] * x + m[9] * y + m[10] * z;
}

static inline double dot(const double *a, const double *b) {
  SPRING_FP_STRICT
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static inline double length(const double *v) {
  SPRING_FP_STRICT
  return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

static inline bool normalize(double *v) {
  SPRING_FP_STRICT
  const double len = length(v);
  if (!(len > 1e-12))
    return false;
  v[0] /= len;
  v[1] /= len;
  v[2] /= len;
  return true;
}

// 親行列が持つ拡大率。半径の換算に使う。
static inline double max_scale(const double *m) {
  SPRING_FP_STRICT
  double best = 0.0;
  for (int c = 0; c < 3; ++c) {
    const double v[3] = {m[c], m[4 + c], m[8 + c]};
    const double len = length(v);
    if (len > best)
      best = len;
  }
  return best;
}

static inline bool invert_affine(const double *m, double *out) {
  SPRING_FP_STRICT
  const double c00 = m[5] * m[10] - m[6] * m[9];
  const double c01 = m[6] * m[8] - m[4] * m[10];
  const double c02 = m[4] * m[9] - m[5] * m[8];
  const double det = m[0] * c00 + m[1] * c01 + m[2] * c02;
  if (!(std::abs(det) > 1e-300))
    return false;
  const double inv = 1.0 / det;
  out[0] = c00 * inv;
  out[1] = (m[2] * m[9] - m[1] * m[10]) * inv;
  out[2] = (m[1] * m[6] - m[2] * m[5]) * inv;
  out[4] = c01 * inv;
  out[5] = (m[0] * m[10] - m[2] * m[8]) * inv;
  out[6] = (m[2] * m[4] - m[0] * m[6]) * inv;
  out[8] = c02 * inv;
  out[9] = (m[1] * m[8] - m[0] * m[9]) * inv;
  out[10] = (m[0] * m[5] - m[1] * m[4]) * inv;
  for (int i = 0; i < 3; ++i) {
    out[4 * i + 3] = -(out[4 * i + 0] * m[3] + out[4 * i + 1] * m[7] +
                       out[4 * i + 2] * m[11]);
  }
  out[12] = 0.0;
  out[13] = 0.0;
  out[14] = 0.0;
  out[15] = 1.0;
  return true;
}

static inline void compose(const double *t, const double *q, const double *s,
                           double *m) {
  SPRING_FP_STRICT
  const double x = q[0], y = q[1], z = q[2], w = q[3];
  m[0] = (1 - 2 * (y * y + z * z)) * s[0];
  m[1] = (2 * (x * y - z * w)) * s[1];
  m[2] = (2 * (x * z + y * w)) * s[2];
  m[3] = t[0];
  m[4] = (2 * (x * y + z * w)) * s[0];
  m[5] = (1 - 2 * (x * x + z * z)) * s[1];
  m[6] = (2 * (y * z - x * w)) * s[2];
  m[7] = t[1];
  m[8] = (2 * (x * z - y * w)) * s[0];
  m[9] = (2 * (y * z + x * w)) * s[1];
  m[10] = (1 - 2 * (x * x + y * y)) * s[2];
  m[11] = t[2];
  m[12] = 0.0;
  m[13] = 0.0;
  m[14] = 0.0;
  m[15] = 1.0;
}

static inline void normalize_quat(double *q) {
  SPRING_FP_STRICT
  const double len =
      std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (!(len > 1e-12)) {
    q[0] = q[1] = q[2] = 0.0;
    q[3] = 1.0;
    return;
  }
  for (int i = 0; i < 4; ++i)
    q[i] /= len;
}

// コマ間の補間用に、ドライバ行列を平行移動・回転・拡大へ分ける。
static inline void decompose(const double *m, Trs &out) {
  SPRING_FP_STRICT
  out.t[0] = m[3];
  out.t[1] = m[7];
  out.t[2] = m[11];
  double r[9];
  for (int c = 0; c < 3; ++c) {
    double v[3] = {m[c], m[4 + c], m[8 + c]};
    const double len = length(v);
    out.s[c] = len;
    if (len > 1e-300) {
      v[0] /= len;
      v[1] /= len;
      v[2] /= len;
    } else {
      v[0] = c == 0;
      v[1] = c == 1;
      v[2] = c == 2;
    }
    r[c] = v[0];
    r[3 + c] = v[1];
    r[6 + c] = v[2];
  }
  const double det = r[0] * (r[4] * r[8] - r[5] * r[7]) -
                     r[1] * (r[3] * r[8] - r[5] * r[6]) +
                     r[2] * (r[3] * r[7] - r[4] * r[6]);
  if (det < 0.0) {
    out.s[0] = -out.s[0];
    r[0] = -r[0];
    r[3] = -r[3];
    r[6] = -r[6];
  }
  double *q = out.q;
  const double trace = r[0] + r[4] + r[8];
  if (trace > 0.0) {
    const double k = std::sqrt(trace + 1.0) * 2.0;
    q[3] = 0.25 * k;
    q[0] = (r[7] - r[5]) / k;
    q[1] = (r[2] - r[6]) / k;
    q[2] = (r[3] - r[1]) / k;
  } else if (r[0] > r[4] && r[0] > r[8]) {
    const double k = std::sqrt(1.0 + r[0] - r[4] - r[8]) * 2.0;
    q[3] = (r[7] - r[5]) / k;
    q[0] = 0.25 * k;
    q[1] = (r[1] + r[3]) / k;
    q[2] = (r[2] + r[6]) / k;
  } else if (r[4] > r[8]) {
    const double k = std::sqrt(1.0 + r[4] - r[0] - r[8]) * 2.0;
    q[3] = (r[2] - r[6]) / k;
    q[0] = (r[1] + r[3]) / k;
    q[1] = 0.25 * k;
    q[2] = (r[5] + r[7]) / k;
  } else {
    const double k = std::sqrt(1.0 + r[8] - r[0] - r[4]) * 2.0;
    q[3] = (r[3] - r[1]) / k;
    q[0] = (r[2] + r[6]) / k;
    q[1] = (r[5] + r[7]) / k;
    q[2] = 0.25 * k;
  }
  normalize_quat(q);
  const double unit[3] = {1,1,1};
  double rotation[16];
  compose(out.t, q, unit, rotation);
  out.sheared = false;
  const double magnitude = std::max({1., std::abs(out.s[0]), std::abs(out.s[1]), std::abs(out.s[2])});
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double residual = i == j ? -out.s[i] : 0.;
      for (int k = 0; k < 3; ++k) residual += rotation[4*k+i] * m[4*k+j];
      out.residual[3*i+j] = residual;
      out.sheared |= std::abs(residual) > 1e-12 * magnitude;
    }
  }
}

static inline void blend(const Trs &a, const Trs &b, double u, double *m) {
  SPRING_FP_STRICT
  Trs r;
  const double dot = a.q[0] * b.q[0] + a.q[1] * b.q[1] + a.q[2] * b.q[2] +
                     a.q[3] * b.q[3];
  const double sign = dot < 0.0 ? -1.0 : 1.0;
  for (int i = 0; i < 3; ++i) {
    r.t[i] = a.t[i] + (b.t[i] - a.t[i]) * u;
    r.s[i] = a.s[i] + (b.s[i] - a.s[i]) * u;
  }
  for (int i = 0; i < 4; ++i)
    r.q[i] = a.q[i] + (sign * b.q[i] - a.q[i]) * u;
  normalize_quat(r.q);
  compose(r.t, r.q, r.s, m);
  if (a.sheared || b.sheared) {
    const double unit[3] = {1,1,1};
    double rotation[16];
    compose(r.t, r.q, unit, rotation);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        for (int k = 0; k < 3; ++k) {
          const int h = 3*k+j;
          m[4*i+j] += rotation[4*i+k] * (a.residual[h] + u*(b.residual[h] - a.residual[h]));
        }
  }
}

static inline void mul_quat(const double *a, const double *b, double *out) {
  SPRING_FP_STRICT
  const double x = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
  const double y = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0];
  const double z = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3];
  const double w = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
  out[0] = x;
  out[1] = y;
  out[2] = z;
  out[3] = w;
}

// 単位ベクトル a を b へ最短で回す回転。
static inline void from_to(const double *a, const double *b, double *q) {
  SPRING_FP_STRICT
  const double r = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + 1.0;
  if (r < 1e-9) {
    // 真逆のときは a に直交する軸で半回転する。
    if (std::abs(a[0]) > std::abs(a[2])) {
      q[0] = -a[1];
      q[1] = a[0];
      q[2] = 0.0;
    } else {
      q[0] = 0.0;
      q[1] = -a[2];
      q[2] = a[1];
    }
    q[3] = 0.0;
  } else {
    q[0] = a[1] * b[2] - a[2] * b[1];
    q[1] = a[2] * b[0] - a[0] * b[2];
    q[2] = a[0] * b[1] - a[1] * b[0];
    q[3] = r;
  }
  normalize_quat(q);
}

// 最近点は半球状の両端を含む閉線分上にある。長さゼロの線分は球になる。
static inline void separation(const double *tail, const double *head, const double *axis,
                              double span, double *delta) {
  SPRING_FP_STRICT
  double along = 0.0;
  for (int k = 0; k < 3; ++k) {
    delta[k] = tail[k] - head[k];
    along += delta[k] * axis[k];
  }
  if (span > 0.0) {
    const double t = std::clamp(along / span, 0.0, 1.0);
    for (int k = 0; k < 3; ++k) delta[k] -= t * axis[k];
  }
}

template <typename Constrain>
static inline bool collide(const SpringCollider &c, const double *world,
                           double joint_radius, const double *origin,
                           double *tail, const Constrain &constrain) {
  SPRING_FP_STRICT
  double head[3], axis[3] = {}, span = 0.0;
  point(world, c.offset, head);
  if (c.capsule) {
    double end[3];
    point(world, c.tail, end);
    for (int k = 0; k < 3; ++k) {
      axis[k] = end[k] - head[k];
      span += axis[k] * axis[k];
    }
  }
  double d[3];
  separation(tail, head, axis, span, d);
  const double reach = joint_radius + c.radius * max_scale(world);
  const double dist = length(d);
  if (dist >= reach) return false;
  if (!normalize(d)) {
    // 球の中心やカプセルの中心線では法線が決まらない。骨と中心線の両方に
    // 直交する方向へ、骨長を保つ円弧上で末端を動かす。
    double bone[3];
    for (int k = 0; k < 3; ++k) bone[k] = tail[k] - origin[k];
    const double bone_len = length(bone);
    if (!normalize(bone)) return false;
    for (int k = 0; k < 3; ++k)
      d[k] = bone[(k + 1) % 3] * axis[(k + 2) % 3] - bone[(k + 2) % 3] * axis[(k + 1) % 3];
    if (!normalize(d)) {
      // 球、または骨と中心線が平行な場合。
      if (std::abs(bone[0]) > std::abs(bone[2])) {
        d[0] = -bone[1]; d[1] = bone[0]; d[2] = 0;
      } else {
        d[0] = 0; d[1] = -bone[2]; d[2] = bone[1];
      }
      normalize(d);
    }
    // 拘束後の末端と閉線分の距離を測る。大きな半球からは90度以上回して抜ける。
    auto clearance = [&](double angle) {
      for (int k = 0; k < 3; ++k)
        tail[k] = origin[k] + bone_len * (bone[k] * std::cos(angle) + d[k] * std::sin(angle));
      constrain(tail);
      double delta[3];
      separation(tail, head, axis, span, delta);
      return length(delta);
    };
    constexpr double pi = 3.14159265358979323846;
    constexpr int intervals = 16;
    double lo = 0.0, hi = 0.0, farthest = 0.0;
    int best = 0;
    for (int i = 1; i <= intervals; ++i) {
      const double angle = pi * i / intervals;
      const double gap = clearance(angle);
      if (gap >= reach) {
        lo = pi * (i - 1) / intervals;
        hi = angle;
        break;
      }
      if (gap > farthest) {
        farthest = gap;
        best = i;
      }
    }
    if (hi == 0.0) {
      // 接線付近の狭い出口も調べる。全方向が内部なら、最も深さが浅い姿勢を採る。
      double left = pi * std::max(0, best - 1) / intervals;
      double right = pi * std::min(intervals, best + 1) / intervals;
      for (int i = 0; i < 48; ++i) {
        const double a = (2.0 * left + right) / 3.0, b = (left + 2.0 * right) / 3.0;
        const double at_a = clearance(a);
        if (at_a < clearance(b)) left = a;
        else right = b;
      }
      hi = (left + right) * 0.5;
      const double peak = clearance(hi);
      if (peak < farthest) hi = pi * best / intervals;
      if (clearance(hi) < reach) return true;
    }
    for (int i = 0; i < 44; ++i) {
      const double middle = (lo + hi) * 0.5;
      if (clearance(middle) < reach) lo = middle;
      else hi = middle;
    }
    clearance(hi);
    return true;
  }
  const double push = reach - dist;
  tail[0] += d[0] * push;
  tail[1] += d[1] * push;
  tail[2] += d[2] * push;
  return true;
}

// 状態は [現在の末端 3J][1つ前の末端 3J][全ノードのワールド行列 16N]。
static inline double *state_cur(const SpringSim *, double *s) { return s; }
static inline double *state_prev(const SpringSim *sim, double *s) {
  return s + 3 * size_t(sim->n_joints);
}
static inline double *state_world(const SpringSim *sim, double *s) {
  return s + 6 * size_t(sim->n_joints);
}

static inline bool valid(const SpringSim *sim) {
  if (!sim || sim->n_nodes < 1 || sim->n_drivers < 1 || sim->n_joints < 0 ||
      sim->n_colliders < 0 || sim->substeps < 1 || (sim->channels != 4 && sim->channels != 7) || !(sim->fps > 0.0))
    return false;
  for (int i = 0; i < sim->n_nodes; ++i) {
    const bool driven = sim->driver[i] >= 0;
    if (sim->driver[i] >= sim->n_drivers || sim->parent[i] >= i ||
        (sim->parent[i] < 0 && !driven))
      return false;
    if (sim->joint_of[i] >= sim->n_joints ||
        (sim->joint_of[i] >= 0 && driven))
      return false;
  }
  for (int j = 0; j < sim->n_joints; ++j) {
    const SpringJoint &joint = sim->joints[j];
    if (joint.node < 0 || joint.node >= sim->n_nodes ||
        sim->joint_of[joint.node] != j || joint.center >= sim->n_nodes ||
        joint.first_collider < 0 || joint.num_colliders < 0 || joint.iterations < 1 || joint.iterations > 4)
      return false;
    for (int k = 0; k < joint.num_colliders; ++k) {
      const int id = sim->collider_ids[joint.first_collider + k];
      if (id < 0 || id >= sim->n_colliders)
        return false;
    }
  }
  for (int c = 0; c < sim->n_colliders; ++c) {
    if (sim->colliders[c].node < 0 || sim->colliders[c].node >= sim->n_nodes)
      return false;
  }
  return true;
}

} // namespace spring

extern "C" int spring_physics_version() { return kSpringPhysicsVersion; }

extern "C" int spring_state_size(const SpringSim *sim) {
  return 6 * sim->n_joints + 16 * sim->n_nodes;
}

// 既定回転のまま全ノードを配置し、末端を静止位置に置く。
extern "C" int spring_init(const SpringSim *sim, const double *drivers,
                           double *state) {
  SPRING_FP_STRICT
  using namespace spring;
  if (!valid(sim))
    return 1;
  double *cur = state_cur(sim, state);
  double *prev = state_prev(sim, state);
  double *world = state_world(sim, state);
  for (int i = 0; i < sim->n_nodes; ++i) {
    double *w = world + 16 * size_t(i);
    const int d = sim->driver[i], parent = sim->parent[i];
    const double *input = d >= 0 ? drivers + 16 * size_t(d) : sim->rest_local + 16 * size_t(i);
    if (parent < 0)
      std::copy_n(input, 16, w);
    else
      mul_affine(world + 16 * size_t(parent), input, w);
  }
  for (int j = 0; j < sim->n_joints; ++j) {
    const SpringJoint &joint = sim->joints[j];
    double tail[3];
    point(world + 16 * size_t(joint.node), joint.tail, tail);
    if (joint.center >= 0) {
      double inv[16];
      if (!invert_affine(world + 16 * size_t(joint.center), inv))
        return 2;
      point(inv, tail, tail);
    }
    for (int k = 0; k < 3; ++k) {
      cur[3 * j + k] = tail[k];
      prev[3 * j + k] = tail[k];
    }
  }
  return 0;
}

// 1コマを substeps 回に分けて進め、各コマ末の関節ローカル回転(xyzw, float32)を書く。
// hold が真なら drivers の先頭コマを固定姿勢として使い続ける（プリロール用）。
extern "C" int spring_advance(const SpringSim *sim, double *state,
                              const double *prev_drivers, const double *drivers,
                              int n_frames, int hold, float *out_rot) {
  SPRING_FP_STRICT
  using namespace spring;
  if (!valid(sim) || n_frames < 0)
    return 1;
  const int nd = sim->n_drivers;
  const int nj = sim->n_joints;
  const int steps = sim->substeps;
  double *cur = state_cur(sim, state);
  double *prev = state_prev(sim, state);
  double *world = state_world(sim, state);
  const double h = 1.0 / (sim->fps * double(steps));
  // 60Hz基準の「1回あたり」の係数を、刻み幅 h の加速度と速度保持率へ直す。
  const double force = kSpringReferenceHz * h * h;
  const double exponent = kSpringReferenceHz * h;
  double *keep = new double[size_t(nj) + 1];
  std::vector<double> interpolated(16 * size_t(nd));
  Trs *from = new Trs[size_t(nd)];
  Trs *to = new Trs[size_t(nd)];
  for (int j = 0; j < nj; ++j) {
    double d = sim->joints[j].drag;
    d = d < 0.0 ? 0.0 : (d > 1.0 ? 1.0 : d);
    keep[j] = std::pow(1.0 - d, exponent);
  }
  for (int d = 0; d < nd; ++d)
    decompose(prev_drivers + 16 * size_t(d), from[d]);
  int status = 0;
  const double *previous = prev_drivers;
  for (int f = 0; f < n_frames && status == 0; ++f) {
    const double *frame = drivers + (hold ? 0 : 16 * size_t(nd) * size_t(f));
    for (int d = 0; d < nd; ++d)
      decompose(frame + 16 * size_t(d), to[d]);
    for (int step = 1; step <= steps; ++step) {
      const bool last = step == steps;
      const double u = double(step) / double(steps);
      const double *input = frame;
      if (!last) {
        for (int d = 0; d < nd; ++d) {
          const size_t offset = 16 * size_t(d);
          double *out = interpolated.data() + offset;
          if (std::equal(previous + offset, previous + offset + 16, frame + offset))
            std::copy_n(frame + offset, 16, out);
          else
            blend(from[d], to[d], u, out);
        }
        input = interpolated.data();
      }
      // 現在時刻の全入力から衝突判定の初期姿勢を作る。循環参照でも前コマに依存しない。
      for (int i = 0; i < sim->n_nodes; ++i) {
        const int d = sim->driver[i], parent = sim->parent[i];
        const double *local = d >= 0 ? input + 16 * size_t(d) : sim->rest_local + 16 * size_t(i);
        double *w = world + 16 * size_t(i);
        if (parent < 0)
          std::copy_n(local, 16, w);
        else
          mul_affine(world + 16 * size_t(parent), local, w);
      }
      for (int i = 0; i < sim->n_nodes; ++i) {
        const int parent = sim->parent[i];
        if (parent < 0)
          continue;
        const double *pw = world + 16 * size_t(parent);
        double *w = world + 16 * size_t(i);
        const int j = sim->joint_of[i];
        if (j < 0) {
          mul_affine(pw, input + 16 * size_t(sim->driver[i]), w);
          continue;
        }
        const SpringJoint &joint = sim->joints[j];
        double base[16]; // 既定回転のままの関節行列
        mul_affine(pw, sim->rest_local + 16 * size_t(i), base);
        const double origin[3] = {base[3], base[7], base[11]};
        double rest_tail[3];
        point(base, joint.tail, rest_tail);
        double axis[3] = {rest_tail[0] - origin[0], rest_tail[1] - origin[1],
                          rest_tail[2] - origin[2]};
        const double len = length(axis);
        double q[4] = {joint.rest_q[0], joint.rest_q[1], joint.rest_q[2],
                       joint.rest_q[3]};
        double local_t[3] = {joint.rest_t[0], joint.rest_t[1], joint.rest_t[2]};
        double inv_base[16];
        if (len > 1e-12 && invert_affine(base, inv_base)) {
          axis[0] /= len;
          axis[1] /= len;
          axis[2] /= len;
          double c[3] = {cur[3 * j], cur[3 * j + 1], cur[3 * j + 2]};
          double p[3] = {prev[3 * j], prev[3 * j + 1], prev[3 * j + 2]};
          const double *center =
              joint.center == i ? base : (joint.center >= 0 ? world + 16 * size_t(joint.center) : nullptr);
          double center_inv[16];
          if (center) {
            // 基準ノードと一緒に動く分は慣性に数えない。
            if (!invert_affine(center, center_inv)) {
              status = 2;
              break;
            }
            point(center, c, c);
            point(center, p, p);
          }
          double next[3];
          for (int k = 0; k < 3; ++k) {
            next[k] = c[k] + (c[k] - p[k]) * keep[j] +
                      axis[k] * (joint.stiffness * force) +
                      joint.gravity_dir[k] * (joint.gravity_power * force);
          }
          // 親が非一様に伸縮すると、回転できる末端の軌跡は世界座標では楕円体になる。
          // 回転の手前の座標で長さを拘束し、履歴と衝突判定の両方に同じ位置を使う。
          const double rest_dir[3] = {joint.tail[0]*joint.rest_s[0], joint.tail[1]*joint.rest_s[1],
                                      joint.tail[2]*joint.rest_s[2]};
          const double rest_len = length(rest_dir);
          auto constrain = [&](double *candidate) {
            double local[3];
            point(inv_base, candidate, local);
            for (int k = 0; k < 3; ++k) local[k] *= joint.rest_s[k];
            if (!normalize(local)) {
              std::copy_n(rest_tail, 3, candidate);
              return;
            }
            for (int k = 0; k < 3; ++k) local[k] *= rest_len / joint.rest_s[k];
            point(base, local, candidate);
          };
          constrain(next);
          const double radius = joint.hit_radius * max_scale(base);
          // 複数の隣接カプセルを順に解くと前の拘束へ戻る場合がある。
          for (int iteration = 0; iteration < joint.iterations; ++iteration) {
            bool touched = false;
            for (int k = 0; k < joint.num_colliders; ++k) {
              const auto &col = sim->colliders[sim->collider_ids[joint.first_collider + k]];
              const auto *matrix = col.node == i ? base : world + 16 * size_t(col.node);
              if (collide(col, matrix, radius, origin, next, constrain)) {
                constrain(next);
                touched = true;
              }
            }
            if (!touched) break;
          }
          if (!(std::isfinite(next[0]) && std::isfinite(next[1]) &&
                std::isfinite(next[2]))) {
            status = 3;
            break;
          }
          // ベルト等の短い飾りは、固定支点の可動球全体が腿の内部に
          // 入ることがある。回転拘束後の残差だけ衣装ボーンの位置で逃がす。
          // 末端と支点に同一の変位を与え、ボーン長と回転を保つ。
          double shift[3] = {};
          if (joint.iterations > 1) {
            double resolved[3] = {next[0], next[1], next[2]};
            for (int pass = 0; pass < 8; ++pass) {
              bool touched = false;
              for (int k = 0; k < joint.num_colliders; ++k) {
                const auto &col = sim->colliders[sim->collider_ids[joint.first_collider + k]];
                const auto *matrix = col.node == i ? base : world + 16 * size_t(col.node);
                double head[3], end[3], line[3], delta[3];
                point(matrix, col.offset, head);
                point(matrix, col.capsule ? col.tail : col.offset, end);
                for (int ax = 0; ax < 3; ++ax) line[ax] = end[ax] - head[ax];
                separation(resolved, head, line, dot(line, line), delta);
                const double depth = radius + col.radius * max_scale(matrix) - length(delta);
                if (depth <= 1e-8) continue;
                if (!normalize(delta)) {
                  for (int ax = 0; ax < 3; ++ax) delta[ax] = resolved[ax] - origin[ax];
                  if (!normalize(delta)) delta[0] = 1;
                }
                for (int ax = 0; ax < 3; ++ax) resolved[ax] += (depth + 1e-7) * delta[ax];
                touched = true;
              }
              if (!touched) break;
            }
            for (int ax = 0; ax < 3; ++ax) shift[ax] = resolved[ax] - next[ax];
            double inv_parent[16];
            if (length(shift) > 0 && invert_affine(pw, inv_parent)) {
              for (int ax = 0; ax < 3; ++ax)
                local_t[ax] += dot(inv_parent + 4 * ax, shift);
            }
          }
          double stored[3] = {next[0] + shift[0], next[1] + shift[1], next[2] + shift[2]};
          if (center)
            point(center_inv, stored, stored);
          for (int k = 0; k < 3; ++k) {
            prev[3 * j + k] = cur[3 * j + k];
            cur[3 * j + k] = stored[k];
          }
          // 回転は拡大の内側に掛かるので、拡大後の向き同士で比べる。
          double local[3];
          point(inv_base, next, local);
          double unit_rest[3] = {rest_dir[0], rest_dir[1], rest_dir[2]};
          for (int k = 0; k < 3; ++k) local[k] *= joint.rest_s[k];
          if (normalize(local) && normalize(unit_rest)) {
            double swing[4];
            from_to(unit_rest, local, swing);
            mul_quat(joint.rest_q, swing, q);
            normalize_quat(q);
          }
        }
        double local_matrix[16];
        compose(local_t, q, joint.rest_s, local_matrix);
        mul_affine(pw, local_matrix, w);
        if (last && out_rot) {
          float *o = out_rot + sim->channels * (size_t(nj) * size_t(f) + size_t(j));
          for (int k = 0; k < 4; ++k)
            o[k] = float(q[k]);
          if (sim->channels == 7)
            for (int k = 0; k < 3; ++k) o[4+k] = float(local_t[k] - joint.rest_t[k]);
        }
      }
      if (status)
        break;
    }
    previous = frame;
    Trs *swap = from;
    from = to;
    to = swap;
  }
  delete[] keep;
  delete[] from;
  delete[] to;
  return status;
}
