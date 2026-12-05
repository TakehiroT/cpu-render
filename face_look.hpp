// 追加テクスチャを使わず、頭座標の楕円体法線と光源・カメラから顔を整える。
#pragma once
static inline void face_point(const ToonFrame &tf, const Target &dst, int x,
                              int y, float depth, float point[3]) {
  const double nx = 2.0 * (x + .5) / dst.width - 1.0;
  const double ny = 1.0 - 2.0 * (y + .5) / dst.height;
  const double *m = tf.inv_mvp;
  const double hw = m[12]*nx + m[13]*ny + m[14]*depth + m[15];
  for (int k=0;k<3;++k)
    point[k] = float((m[4*k]*nx+m[4*k+1]*ny+m[4*k+2]*depth+m[4*k+3])/hw);
}
static inline float face_normal(const FaceLook &f, const float point[3], float n[3]) {
  float local[3], sphere[3]{};
  float distance = 0.f;
  for (int k=0;k<3;++k) {
    local[k] = 0.f;
    for (int j=0;j<3;++j) local[k] += f.basis[3*j+k]*(point[j]-f.center[j]);
    const float r = local[k]/f.radius[k];
    distance += r*r;
  }
  const float weight = std::clamp((1.7f-distance)/.7f,0.f,1.f);
  if (f.normal_strength == 0.f || weight == 0.f) return weight;
  for (int k=0;k<3;++k)
    for (int j=0;j<3;++j) sphere[k] += f.basis[3*k+j]*local[j]/(f.radius[j]*f.radius[j]);
  float len = std::sqrt(sphere[0]*sphere[0]+sphere[1]*sphere[1]+sphere[2]*sphere[2]);
  if (len < 1e-9f) return weight;
  const float strength = f.normal_strength*weight;
  for (int k=0;k<3;++k) n[k] = n[k]*(1.f-strength)+sphere[k]/len*strength;
  len = std::max(1e-9f,std::sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]));
  for (int k=0;k<3;++k) n[k] /= len;
  return weight;
}
static inline float face_shadow(const FaceLook &f, const ToonFrame &tf,
                                const Target &dst,int x,int y,float depth) {
  if (!f.hair_depth || f.shadow_opacity == 0.f) return 0.f;
  const float sx = (tf.view[0]*dst.light[0]+tf.view[1]*dst.light[1]+tf.view[2]*dst.light[2]);
  const float sy = -(tf.view[3]*dst.light[0]+tf.view[4]*dst.light[1]+tf.view[5]*dst.light[2]);
  const float px = (x+.5f)*f.hair_width/dst.width + sx*f.shadow_offset*f.hair_height;
  const float py = (y+.5f)*f.hair_height/dst.height + sy*f.shadow_offset*f.hair_height;
  const float r = f.shadow_softness*f.hair_height;
  float covered = 0.f;
  const float offsets[5][2] = {{0,0},{1,0},{-1,0},{0,1},{0,-1}};
  for (const auto &offset:offsets) {
    const float sx=px+r*offset[0]-.5f, sy=py+r*offset[1]-.5f;
    const int ix=int(std::floor(sx)), iy=int(std::floor(sy));
    const float fx=sx-ix, fy=sy-iy;
    for(int dy=0;dy<2;++dy) for(int dx=0;dx<2;++dx) {
      const int ax=ix+dx, ay=iy+dy;
      if(ax>=0 && ay>=0 && ax<f.hair_width && ay<f.hair_height &&
         f.hair_depth[ay*f.hair_width+ax]<depth-2e-5f)
        covered+=.2f*(dx?fx:1.f-fx)*(dy?fy:1.f-fy);
    }
  }
  return covered*f.shadow_opacity;
}
static inline void eye_highlight(const FaceLook &f,const ToonFrame &tf,
                                 const Target &dst,const float point[3],float col[3]) {
  if (f.highlight_strength == 0.f) return;
  float near=0.f, other=0.f;
  for(int k=0;k<3;++k) {
    const float a=point[k]-f.center[k], b=point[k]-f.eye_other[k];
    near+=a*a; other+=b*b;
  }
  const float *center=other<near?f.eye_other:f.center;
  float normal[3], half[3];
  float nn=0.f, vv=0.f;
  for(int k=0;k<3;++k) {
    normal[k]=point[k]-center[k]; nn+=normal[k]*normal[k];
    half[k]=tf.ortho?tf.view[6+k]:tf.eye[k]-point[k]; vv+=half[k]*half[k];
  }
  nn=std::max(1e-9f,std::sqrt(nn)); vv=std::max(1e-9f,std::sqrt(vv));
  float hh=0.f;
  for(int k=0;k<3;++k) { half[k]=half[k]/vv+dst.light[k]; hh+=half[k]*half[k]; }
  hh=std::max(1e-9f,std::sqrt(hh));
  float dot=0.f;
  for(int k=0;k<3;++k) dot+=normal[k]/nn*half[k]/hh;
  const float value=std::exp((std::min(1.f,dot)-1.f)/(f.highlight_size*f.highlight_size))*f.highlight_strength;
  for(int k=0;k<3;++k) col[k]+=value*dst.light_color[k]*dst.diffuse;
}
