// glTF の非インデックス化した三角形を公式 MikkTSpace のコールバックに接続する。
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include "third_party/mikktspace/mikktspace.h"

namespace tangent {
struct Mesh {
  const float *positions, *normals, *uv;
  int faces;
  float *output;
};
inline const Mesh &mesh(const SMikkTSpaceContext *ctx) {
  return *static_cast<const Mesh *>(ctx->m_pUserData);
}
} // namespace tangent

extern "C" int generate_tangents(const float *pos, const float *nrm,
                                 const float *uv, int n_tris, float *out) {
  if (!pos || !nrm || !uv || !out || n_tris < 1 ||
      n_tris > std::numeric_limits<int>::max() / 12)
    return -1;
  for (int i = 0; i < n_tris * 9; ++i)
    if (!std::isfinite(pos[i]) || !std::isfinite(nrm[i])) return -1;
  for (int i = 0; i < n_tris * 6; ++i)
    if (!std::isfinite(uv[i])) return -1;

  tangent::Mesh data{pos, nrm, uv, n_tris, out};
  SMikkTSpaceInterface io{};
  io.m_getNumFaces = [](const SMikkTSpaceContext *ctx) { return tangent::mesh(ctx).faces; };
  io.m_getNumVerticesOfFace = [](const SMikkTSpaceContext *, int) { return 3; };
  io.m_getPosition = [](const SMikkTSpaceContext *ctx, float p[], int f, int v) {
    std::copy_n(tangent::mesh(ctx).positions + 3 * (3 * f + v), 3, p);
  };
  io.m_getNormal = [](const SMikkTSpaceContext *ctx, float p[], int f, int v) {
    std::copy_n(tangent::mesh(ctx).normals + 3 * (3 * f + v), 3, p);
  };
  io.m_getTexCoord = [](const SMikkTSpaceContext *ctx, float p[], int f, int v) {
    std::copy_n(tangent::mesh(ctx).uv + 2 * (3 * f + v), 2, p);
  };
  io.m_setTSpaceBasic = [](const SMikkTSpaceContext *ctx, const float p[],
                           float sign, int f, int v) {
    float *dst = tangent::mesh(ctx).output + 4 * (3 * f + v);
    std::copy_n(p, 3, dst);
    dst[3] = sign; // 入力UVを反転していないので B = sign * cross(N, T)。
  };
  SMikkTSpaceContext context{&io, &data};
  return genTangSpaceDefault(&context) ? 0 : -1;
}
