// v4 の材質別照明。入力はリニア RGB、位置・方向はワールド座標。
#pragma once
#include "v4_types.hpp"
#include <map>
namespace v4 {
using pbr::V;
enum Role { Generic = 1, Skin, Eye, Hair, Cloth, Leather, Enamel, Metal };

inline double sat(double x) { return std::clamp(x, 0., 1.); }
inline double smooth(double lo, double hi, double x) {
  const double a = sat((x-lo)/(hi-lo));
  return a*a*(3.-2.*a);
}
inline V local(const FaceLook &f, V v) {
  V r{};
  for (int k=0;k<3;++k)
    for (int j=0;j<3;++j) r[k] += f.basis[3*j+k]*v[j];
  return r;
}

// 頭座標の半平面と円の符号付き距離を合成。鼻の影と頬の明部を光の側へ反転する。
inline float face_ramp(const FaceLook &f, V point, V direction, double softness) {
  const V l = local(f, direction);
  for (int k=0;k<3;++k) point[k] -= f.center[k];
  const V p = local(f, point);
  const double x = p[0]/f.radius[0]*(l[0]<0 ? -1 : 1);
  const double y = p[1]/f.radius[1];
  const double lateral = std::abs(l[0]);
  const double edge = (x*lateral + .62*l[2] + .21*y*l[1]) /
                      std::max(.1, std::hypot(lateral, .21*l[1]));
  const double nose = std::hypot(x+.045*lateral, y+.08+.035*l[1])-.073*lateral;
  const double cheek = .28-std::hypot(x-.36,y+.21);
  const double sd = std::min(std::max(edge, cheek+std::min(0., l[2])), nose+.12*sat(l[2]));
  return float(smooth(-softness, softness, sd));
}

// スクリーン空間の法線勾配から微小面の分散を推定し、小さな鏡面の点滅を緩和する。
inline double normal_variance(const SetupTri &tri, const Vertex *verts) {
  V normals[3];
  for (int i=0;i<3;++i) normals[i]=pbr::unit(vec(verts[tri.vidx[i]].normal));
  double var=0;
  for (int c=0;c<3;++c) {
    double dx=0,dy=0;
    for (int i=0;i<3;++i) {
      const double n=normals[i][c];
      dx+=n*tri.dx[i]; dy+=n*tri.dy[i];
    }
    var+=(dx*dx+dy*dy)/(double(tri.area)*tri.area);
  }
  return var;
}

inline double roughness(const SetupTri &tri, double r, double amount) {
  if (amount <= 0) return r;
  return std::sqrt(std::min(1., r*r + std::min(.28,amount*tri.normal_variance)));
}

inline V indirect(const pbr::Map &env, V p, V n, double flatten) {
  const auto [x,y,z] = n;
  const double sh[9]={.2820947918,.4886025119*y,.4886025119*z,.4886025119*x,
      1.092548431*x*y,1.092548431*y*z,.3153915653*(3*z*z-1),
      1.092548431*x*z,.5462742153*(x*x-y*y)};
  V result{};
  pbr::for_probes(env,p,[&](const pbr::Map &probe, double weight) {
    for (int k=0;k<3;++k) {
      // SH の定数項が全球面平均。MToon の giEqualizationFactor でそこへ寄せる。
      double e=0;
      for (int i=1;i<9;++i) e+=sh[i]*probe.sh[3*i+k];
      e = sh[0]*probe.sh[k]+(1-flatten)*e;
      result[k]+=weight*std::max(0.,e)/pbr::pi;
    }
  });
  return result;
}

inline void baked(const LightMap &lm, V p, V n, V base, float *rgb) {
  const int a=lm.axis;
  const double scale=lm.gain*std::max(0.,n[a]);
  const double u=(p[(a+1)%3]-lm.offset[0])*lm.scale[0];
  const double v=(p[(a+2)%3]-lm.offset[1])*lm.scale[1];
  for (int c=0;c<3;++c)
    rgb[c]+=float(scale*base[c]*pbr::bilinear(lm.pixels,lm.size,lm.size,3,c,u,v,false));
}

inline V world_vertex(const ToonFrame &tf, const Vertex &vertex) {
  V point{};
  for (int j=0;j<3;++j)
    for (int k=0;k<4;++k) point[j]+=tf.inv_mvp[4*j+k]*vertex.clip[k];
  return point;
}

inline bool needs_strands(const BatchDesc &b) {
  return !b.tangent && b.uv && b.mat->mode==3 && b.mat->style &&
         b.mat->style->role==Hair && b.mat->style->hair_reflection>0;
}

// 接線のない髪では、変形後の UV の v 方向を共有頂点で平均する。UV の継ぎ目はまたがない。
using StrandSums = std::vector<std::array<float,3>>;
inline void accumulate_strands(const BatchDesc &b, float *frames, StrandSums *shared) {
  for (int i=0;i<b.n_tris;++i) {
    const uint32_t *idx=b.indices+3*size_t(i);
    if (std::max({idx[0],idx[1],idx[2]})>=uint32_t(b.n_verts)) continue;
    // 複数UVの b.uv は面内の重心座標。基本色と同じ面別UVに戻してから毛流れを求める。
    const int face=b.mat->has_face_uv ? int(b.color[4*size_t(idx[0])+3]) : 0;
    ToonUV uv[3];
    const double *p[3];
    for (int j=0;j<3;++j) {
      const float *input=b.uv+2*size_t(idx[j]);
      uv[j]=source_uv(b.mat->base,{input[0],input[1]},face);
      p[j]=b.pos+3*size_t(idx[j]);
    }
    const double du1=uv[1].u-uv[0].u, du2=uv[2].u-uv[0].u;
    const double det=du1*(uv[2].v-uv[0].v)-du2*(uv[1].v-uv[0].v);
    if (std::abs(det)<1e-14) continue;
    V t{};
    for (int k=0;k<3;++k) t[k]=du1*(p[2][k]-p[0][k])-du2*(p[1][k]-p[0][k]);
    const double scale=std::copysign(1.,det)/std::sqrt(std::max(1e-30,pbr::dot(t,t)));
    for (int j=0;j<3;++j) {
      float *sum=shared ? (*shared)[b.source_vertices[idx[j]]].data()
                        : frames+kTangentStride*size_t(idx[j])+3;
      for (int k=0;k<3;++k) sum[k]+=float(t[k]*scale);
    }
  }
}

inline void finish_strands(const BatchDesc &b, float *frames, const StrandSums *shared) {
  for (int i=0;i<b.n_verts;++i) {
    float *t=frames+kTangentStride*size_t(i)+3;
    if (shared) std::copy_n((*shared)[b.source_vertices[i]].data(),3,t);
    const float len=std::sqrt(t[0]*t[0]+t[1]*t[1]+t[2]*t[2]);
    if (len>1e-8f) for (int k=0;k<3;++k) t[k]/=len;
  }
}

inline void build_strands(const BatchDesc *batches, int count, const std::vector<int> &offsets,
                          float *frames) {
  // 面別UVは同一プリミティブの全チャンクで合算してから、元の頂点の方向を各コーナーに戻す。
  std::map<int,StrandSums> groups;
  for (int i=0;i<count;++i) {
    const auto &b=batches[i];
    if (!b.n_tris || !needs_strands(b)) continue;
    float *dst=frames+kTangentStride*size_t(offsets[i]);
    if (b.source_vertices) {
      auto &sums=groups[b.source_group];
      sums.resize(size_t(b.source_count));
      accumulate_strands(b,dst,&sums);
    } else {
      accumulate_strands(b,dst,nullptr);
      finish_strands(b,dst,nullptr);
    }
  }
  if (groups.empty()) return;
  for (int i=0;i<count;++i) {
    const auto &b=batches[i];
    if (b.source_vertices && b.n_tris && needs_strands(b))
      finish_strands(b,frames+kTangentStride*size_t(offsets[i]),&groups.at(b.source_group));
  }
}

// 既存の髪シェーダーは面単位の計算を保つ。
inline V strand(const SetupTri &tri, const Vertex *verts, const ToonFrame &tf, V n,
                const float weights[3]) {
  V t{};
  const auto &batch=tf.batches[tri.batch_idx];
  if (tf.tanframes && (batch.tangent || needs_strands(batch))) {
    for (int i=0;i<3;++i) {
      const float *b=tf.tanframes+kTangentStride*size_t(tri.vidx[i])+3;
      for(int k=0;k<3;++k) t[k]+=weights[i]*b[k];
    }
  } else {
    V p[3]{};
    for (int i=0;i<3;++i) p[i]=world_vertex(tf,verts[tri.vidx[i]]);
    const double u0=verts[tri.vidx[0]].uv[0];
    const double a=verts[tri.vidx[1]].uv[0]-u0, b=verts[tri.vidx[2]].uv[0]-u0;
    for (int k=0;k<3;++k) t[k]=a*(p[2][k]-p[0][k])-b*(p[1][k]-p[0][k]);
  }
  if (pbr::dot(t,t)<1e-22) t={0,1,0};
  const double d=pbr::dot(t,n);
  for(int k=0;k<3;++k) t[k]-=d*n[k];
  return pbr::unit(t);
}

inline V from_eye(const FaceLook &f, V p) {
  V a{}, b{};
  for (int k=0;k<3;++k) { a[k]=p[k]-f.center[k]; b[k]=p[k]-f.eye_other[k]; }
  return pbr::dot(a,a)<pbr::dot(b,b)?a:b;
}

// 角膜の奥にある虹彩面まで視線を延長し、頭のXYから三角形のUVへ戻す。
// 外周では変位をゼロにし、アルファ判定と角膜反射は元の表面に残す。
inline void iris_uv(const Material &mat, const ToonFrame &tf, V p,
                    const Vertex &a, const Vertex &b, const Vertex &c, ToonSurface &surf) {
  if (mat.style->iris_depth==0 || !mat.base.pixels) return;
  const V eye=from_eye(mat.face,p);
  const V q=local(mat.face,pbr::unit(eye));
  const double mask=1.-smooth(.27,.56,std::hypot(q[0],q[1]));
  if (mask==0.) return;
  V view{};
  for(int k=0;k<3;++k) view[k]=tf.ortho?tf.view[k+6]:tf.eye[k]-p[k];
  view=local(mat.face,pbr::unit(view));
  const double depth=mask*mat.style->iris_depth*std::sqrt(pbr::dot(eye,eye))*.52;
  const double du=-depth*view[0]/std::max(.55,view[2]);
  const double dv=-depth*view[1]/std::max(.55,view[2]);
  const V o=local(mat.face,world_vertex(tf,a));
  V u=local(mat.face,world_vertex(tf,b)), v=local(mat.face,world_vertex(tf,c));
  for (int k=0;k<2;++k) {u[k]-=o[k]; v[k]-=o[k];}
  const double det=u[0]*v[1]-u[1]*v[0];
  if (std::abs(det)<1e-14) return;
  const double i=(du*v[1]-dv*v[0])/det, j=(dv*u[0]-du*u[1])/det;
  auto shift=[&](int k){return float((b.uv[k]-a.uv[k])*i+(c.uv[k]-a.uv[k])*j);};
  surf.input.u+=shift(0);
  surf.input.v+=shift(1);
  surf.common=animate_uv(mat,surf.time,surf.input,surf.rotation);
  surf.base=toon_color(mat,mat.base,surf);
}

inline void eye(const FaceLook &f, V p, V v, V light, const ToonStyle &s, float *rgb) {
  const V normal=pbr::unit(from_eye(f,p));
  const V q=local(f,normal), view=local(f,v);
  const double x=q[0]-view[0]*s.iris_depth*.52, y=q[1]-view[1]*s.iris_depth*.52;
  const double edge=smooth(.27,.59,std::hypot(x,y));
  const double glow=std::exp(-22.*(x*x+(y+.32)*(y+.32)));
  const double fresnel=std::pow(1.-sat(pbr::dot(v,normal)),3.);
  auto glint=[&](double dx,double dy,double width) {
    V h=pbr::unit({v[0]+light[0]+dx,v[1]+light[1]+dy,v[2]+light[2]});
    return std::exp((std::min(1.,pbr::dot(normal,h))-1)/width);
  };
  const double sparkle=s.specular*(3.8*glint(-.04,.11,.0032)+2.2*glint(.22,.27,.00083)+
                                  1.8*glint(.93,-.8,.0015)+.38*fresnel);
  const double gain=1.32-.72*edge-.47*sat(y*3);
  for (int k=0;k<3;++k)
    rgb[k]=float(rgb[k]*gain+sparkle+glow*(k==2?.65:k==1?.14:.08));
}

// 主光源とステージ照明の両方で、影・距離減衰を適用した入射光を使う。
template <class Response>
inline void illuminate(const Target &dst, const LightTile *lights, V p, V n, float vis,
                       Response response) {
  response(vec(dst.light),dst.light_color,dst.diffuse*vis);
  if (lights) {
    float unused[3];
    accumulate_lights(*lights,p.data(),n.data(),false,0,1,unused,nullptr,nullptr,response);
  }
}

inline void hair_gloss(V n, V t, V v, V l, const float *color, double power, double rough,
                       double aniso, const float *lit, float *rgb) {
  const double nl=pbr::dot(n,l);
  if (power<=0 || nl<=-.28) return;
  const V h=pbr::unit({l[0]+v[0],l[1]+v[1],l[2]+v[2]});
  const double nh=sat(pbr::dot(n,h)), th=pbr::dot(t,h);
  // 毛流れから互いに逆向きに傾けた表面反射と、髪色の透過反射。
  const double width=.017+.135*rough;
  const double a=(th-.075*nh)/width, b=(th+.16*nh)/(1.55*width);
  const double facing=smooth(-.28,.35,nl);
  const double gloss=smooth(.07,.93,nh)*facing;
  const double primary=1.65*std::exp(-.5*a*a)*gloss;
  const double secondary=.85*std::exp(-.5*b*b)*gloss;
  const double iso=(1-aniso)*facing*std::pow(nh,2./(rough*rough));
  for (int k=0;k<3;++k) {
    const double fiber=primary*(.82+.18*lit[k])+secondary*lit[k];
    rgb[k]+=float(power*color[k]*(aniso*fiber+iso));
  }
}

inline void shade(const ToonStyle &s, const Material &mat, const ToonFrame &tf,
                  const SetupTri &tri, const Vertex *verts, const float weights[3],
                  const Target &dst, V p, V n, const float *lit, float vis, float ao,
                  const LightTile *lights, float *rgb) {
  V v{};
  for(int k=0;k<3;++k) v[k]=tf.ortho?tf.view[k+6]:tf.eye[k]-p[k];
  v=pbr::unit(v);
  const V l=vec(dst.light), h=pbr::unit({v[0]+l[0],v[1]+l[1],v[2]+l[2]});
  const double nl=pbr::dot(n,l), nv=sat(pbr::dot(n,v)), nh=sat(pbr::dot(n,h));
  const double grazing=1.-nv, rim=grazing*grazing*smooth(-.8,.65,-nl+.2);
  const double r=roughness(tri,s.roughness,s.spec_aa);
  V gi{};
  if (tf.environment && tf.environment->sh)
    gi=indirect(*tf.environment,p,n,s.gi_flatten);
  const double wrap=sat((nl+.38)/1.38);
  const double skin=s.role==Skin ? s.scatter : 0.;
  const double key=(.14+.86*wrap)*(.42+.58*vis);
  const double metallic=s.role==Metal ? 1.:0.;
  for (int k=0;k<3;++k) {
    const double bounce=gi[k]*tf.environment_strength*ao;
    rgb[k]=float(rgb[k]*(1-.23*metallic)+
                 lit[k]*((1.-metallic)*bounce+key*s.key[k])+
                 rim*s.rim[k]*(.28+.72*lit[k])+
                 skin*(1.-wrap)*lit[k]*(k==0?.26:k==1?.09:.07));
  }
  if (s.role==Eye && mat.face.role==2) { eye(mat.face,p,v,l,s,rgb); return; }
  if (s.role==Skin && s.skin_transmission>0) {
    // 逆光のとき輪郭に近い面ほど薄いと近似する。材質のアルファ値は変えない。
    const double thin=(.09+.91*grazing*grazing)*s.skin_transmission*ao;
    illuminate(dst,lights,p,n,vis,[&](V dir,const float *color,double power) {
      const double back=sat((.36-pbr::dot(n,dir))/1.36);
      const double forward=sat(-pbr::dot(v,dir));
      const double energy=thin*back*(.38+1.62*forward*forward)*power;
      const double tint[3]={1.,.37,.22};
      for (int k=0;k<3;++k)
        rgb[k]+=float(energy*color[k]*tint[k]*lit[k]);
    });
  }
  if (s.specular<=0) return;
  if (s.role==Metal) {
    const V color={.48+.4*lit[0],.5+.4*lit[1],.58+.4*lit[2]};
    const pbr::Surface metal(n,v,color,1.,r,tf.environment);
    float spec[3]{};
    metal.direct(l,dst.light_color,dst.diffuse*vis,spec);
    if (tf.environment && tf.environment->sh)
      pbr::environmental(metal,*tf.environment,tf.environment_strength*ao,spec,&p);
    if (lights) {
      float added[3];
      accumulate_lights(*lights,p.data(),n.data(),false,0,1,added,nullptr,&metal);
      for (int k=0;k<3;++k) spec[k]+=added[k];
    }
    for(int k=0;k<3;++k) rgb[k]+=float(s.specular*spec[k]/(1.+.12*spec[k]));
    return;
  }
  double spec=0.;
  if (s.role==Hair) {
    const V t=strand(tri,verts,tf,n,weights);
    const double aniso=sat(mat.anisotropy);
    if (s.hair_reflection>0) {
      const double strength=s.specular*s.hair_reflection;
      illuminate(dst,lights,p,n,vis,[&](V dir,const float *color,double power) {
        hair_gloss(n,t,v,dir,color,strength*power,r,aniso,lit,rgb);
      });
      if (tf.environment && tf.environment->sh && tf.environment->mips) {
        const pbr::Surface surface(n,v,{0,0,0},0.,r,tf.environment);
        pbr::environmental(surface,*tf.environment,strength*tf.environment_strength*ao,rgb,&p);
      }
      if (s.hair_reflection>=1) return;
    }
    const double d=pbr::dot(t,h);
    const double w=.026+.18*r;
    const double band=std::exp(-.5*d*d/(w*w));
    const double second=std::exp(-.5*std::pow((std::abs(d)-.23)/(w*.62),2.));
    spec=(aniso*(band+.3*second)*smooth(.25,.92,nh)*(.4+.6*nv)+
          (1.-aniso)*std::pow(nh,2./(r*r)))*(1.-s.hair_reflection);
  } else if (s.role==Cloth) {
    spec=(.12+.88*std::pow(grazing,3.))*wrap;
  } else if (s.role==Leather || s.role==Enamel || s.role==Skin) {
    spec=std::pow(nh,std::max(2.,2./(r*r)-2.))*(.35+.65*wrap);
    if (s.role==Enamel) spec+=.38*std::pow(grazing,4.);
  }
  for(int k=0;k<3;++k)
    rgb[k]+=float(s.specular*spec*vis*dst.diffuse*dst.light_color[k]*(.7+.3*lit[k]));
}
} // namespace v4
