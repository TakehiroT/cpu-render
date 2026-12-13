// 材質、ラスタライザー、仕上げ処理で共有する型。Python 側の配置と揃える。
#pragma once
#include <array>
#include <cstdint>

struct ToonStyle {
  int role;
  float key[3], rim[3], gi_flatten, specular, roughness, sdf, iris_depth,
      scatter, fade, spec_aa, hair_reflection, skin_transmission;
};
struct LightMap {
  const float *pixels;
  int size, axis;
  float offset[2], scale[2], gain;
};

// 全チャンネルは同じ可視サブサンプルを表す。
struct AovPixel {
  float depth, normal[3], albedo[3];
  int32_t batch;
};
static_assert(sizeof(AovPixel) == 32);

namespace v4 {
inline std::array<double, 3> vec(const float *a) { return {a[0], a[1], a[2]}; }
} // namespace v4
