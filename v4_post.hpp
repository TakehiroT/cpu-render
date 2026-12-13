#pragma once
#include "pbr.hpp"
#include "post.hpp"
#include "v4_types.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>

extern "C" int style_v4_layout(std::size_t style, std::size_t map) {
  return sizeof(ToonStyle)==style && sizeof(LightMap)==map;
}

// 彩度・露出の計算も履歴クリップもリニア HDR 上で行う。前の出力を再帰的に読まない。
extern "C" void v4_temporal(float *dst, const float *current, const float *history,
                             const AovPixel *cur, const AovPixel *adj, const AovPixel *motion,
                             const int *match, int count, const double *m, int w, int h,
                             float offset, float strength) {
  post::rows(h, [&](int first) {
    for (int y=first; y<std::min(first+8,h); ++y) for (int x=0;x<w;++x) {
      const int i=y*w+x, id=motion[i].batch;
      const float *a=current+3*i;
      float *out=dst+3*i;
      std::copy_n(a,3,out);
      if (id<=0 || id>=count || match[2*id]!=cur[i].batch || match[2*id+1]<=0 ||
          std::abs(motion[i].depth-cur[i].depth)>.001f*std::max(1.f,cur[i].depth)) continue;
      const float *p=motion[i].albedo;
      auto project=[&](int r){return p[0]*m[r]+p[1]*m[r+1]+p[2]*m[r+2]+m[r+3];};
      const double z=project(12);
      if (!(z>1e-6)) continue;
      // 隣接フレームの投影位置と現在のサブサンプル位置との差が画面上の移動ベクトル。
      const double dx=(1+project(0)/z)*.5*w-offset-x;
      const double dy=(1-project(4)/z)*.5*h-offset-y;
      const double u=x+dx, v=y+dy;
      if (!(u>=0 && v>=0 && u<w-1 && v<h-1)) continue;
      const int l=int(u), t=int(v);
      float prev[3]{}, total=0;
      for (int j=0;j<2;++j) for (int k=0;k<2;++k) {
        const int q=(t+j)*w+l+k;
        if (adj[q].batch!=match[2*id+1] ||
            std::abs(adj[q].depth-z)>.004+z*.012 ||
            pbr::dot(v4::vec(cur[i].normal),v4::vec(adj[q].normal))<.65) continue;
        const float weight=float((k?u-l:1-u+l)*(j?v-t:1-v+t));
        total+=weight;
        for (int c=0;c<3;++c) prev[c]+=weight*history[3*q+c];
      }
      if (total<.5f) continue;
      float low[3]={a[0],a[1],a[2]}, high[3]={a[0],a[1],a[2]};
      for (int j=std::max(0,y-1);j<=std::min(y+1,h-1);++j)
        for (int k=std::max(0,x-1);k<=std::min(x+1,w-1);++k)
          for(int c=0;c<3;++c) {
            const float val=current[3*(j*w+k)+c];
            low[c]=std::min(low[c],val);
            high[c]=std::max(high[c],val);
          }
      float delta=0;
      for (int c=0;c<3;++c) {
        prev[c]=std::clamp(prev[c]/total,low[c],high[c]);
        delta=std::max(delta,std::abs(prev[c]-a[c])/(.16f+std::abs(a[c])+std::abs(prev[c])));
      }
      const float mix=float(strength*total*(1.-delta*delta)/(1.+.001*(dx*dx+dy*dy)));
      for (int c=0;c<3;++c) out[c]=a[c]+mix*(prev[c]-a[c]);
    }
  });
}

struct FilmV4 {
  float saturation, tint[3], shoulder, skin, density, start, air[3], threshold;
};
struct PassV4 {
  float exposure, skin, bloom;
};

extern "C" void v4_finish(float *hdr, float *bright, float *skin,
                           const AovPixel *pixels, const PassV4 *meta, int count,
                           const FilmV4 *f, int w, int h) {
  post::rows(h, [&](int first) {
    for (int i=first*w; i<std::min(first+8,h)*w; ++i) {
      const int id=pixels[i].batch;
      const auto &b=meta[id>0 && id<count?id:0];
      float *rgb=hdr+3*i;
      const float alpha=f->skin*b.skin;
      if (skin) skin[i]=alpha;
      const float lum=.2126f*rgb[0]+.7152f*rgb[1]+.0722f*rgb[2];
      const float air=id>0 ? 1.f-std::exp(-f->density*std::max(0.f,pixels[i].depth-f->start)) : 0.f;
      for (int c=0;c<3;++c) {
        const float graded=(lum+(rgb[c]-lum)*f->saturation)*f->tint[c];
        const float value=std::max(0.f,(graded+(rgb[c]-graded)*alpha)*b.exposure);
        rgb[c]=value+(f->air[c]-value)*air;
      }
      const float peak=std::max({rgb[0],rgb[1],rgb[2]});
      const float over=std::max(0.f,peak-.8f);
      // 共有倍率の肩で高輝度の色相を維持する。
      const float gain=1.f-over/std::max(.001f,peak)*(1.f-1.f/(1.f+over*f->shoulder));
      const float k=std::max(.001f,.35f*f->threshold);
      const float x=std::clamp(peak-f->threshold+k,0.f,2*k);
      const float bloom=b.bloom*std::max(peak-f->threshold,x*x/(4*k))/std::max(.001f,peak);
      for (int c=0;c<3;++c) {
        if (bright) bright[3*i+c]=rgb[c]*bloom;
        rgb[c]*=gain;
      }
    }
  });
}

// 放射歪曲。周辺を拡大する場合にもフレームの端を引き延ばさないよう画角を補正。
template <class Write>
static void lens_pixels(int w, int h, float distortion, Write write) {
  const double r2=.25*(1.+double(w)*w/(double(h)*h));
  post::rows(h,[&](int first) {
    for (int y=first;y<std::min(h,first+8);++y) for(int x=0;x<w;++x) {
      const double dx=(x+.5-.5*w)/h, dy=(y+.5-.5*h)/h;
      const double scale=(1.+distortion*(dx*dx+dy*dy)/r2)/(1.+std::max(0.f,distortion));
      const double u=.5+dx*scale*h/w, v=.5+dy*scale;
      write(y*w+x,u,v);
    }
  });
}

extern "C" void v4_lens(float *dst, const float *src, int w, int h, float distortion) {
  lens_pixels(w, h, distortion, [&](int i, double u, double v) {
    for (int k = 0; k < 3; ++k)
      dst[3*i+k] = float(pbr::bilinear(src, w, h, 3, k, u, v, false));
  });
}

extern "C" void v4_lens_mask(float *dst, const float *src, int w, int h, float distortion) {
  lens_pixels(w, h, distortion, [&](int i, double u, double v) {
    dst[i] = float(pbr::bilinear(src, w, h, 1, 0, u, v, false));
  });
}

// IDを補間せず、深度・法線・アルベド・動きベクトルも同じ面から選ぶ。
template <class Write>
static void lens_nearest(int w, int h, float distortion, Write write) {
  lens_pixels(w, h, distortion, [&](int i, double u, double v) {
    const int x = std::clamp(int(u*w), 0, w-1);
    const int y = std::clamp(int(v*h), 0, h-1);
    write(i, y*w+x);
  });
}

extern "C" void v4_lens_aov(AovPixel *dst, const AovPixel *src, int w, int h, float distortion) {
  lens_nearest(w, h, distortion, [&](int i, int q) { dst[i] = src[q]; });
}

extern "C" void v4_lens_motion(float *dst, const float *src, int w, int h, float distortion,
                               float offset, int sign) {
  const double half_diag = .5 * std::hypot(w, h);
  const double a = std::sqrt(3. * std::abs(distortion));
  // lens_pixels の逆写像。半対角で正規化した表示半径 d について
  // d + k*d^3 = r*(1+max(0,k)) を解き、中心から連続な解を採用する。
  auto project = [&](double &x, double &y) {
    const double r = std::hypot(x, y) / half_diag;
    if (r == 0 || distortion == 0) return true;
    const double t = 1.5 * a * r * (1. + std::max(0.f, distortion));
    if (distortion < 0 && t > 1.) return false; // 画面外で逆写像が折り返す範囲
    const double d = 2. / a * (distortion > 0 ? std::sinh(std::asinh(t) / 3.)
                                               : std::sin(std::asin(t) / 3.));
    x *= d / r;
    y *= d / r;
    return true;
  };
  lens_nearest(w, h, distortion, [&](int i, int q) {
    const float *v = src + 3*q;
    float *out = dst + 3*i;
    std::fill_n(out, 3, 0.f);
    if (!v[2]) return;
    double x = q % w + double(offset) - .5*w, y = q / w + double(offset) - .5*h;
    double adj_x = x + sign*v[0], adj_y = y + sign*v[1];
    if (!project(x,y) || !project(adj_x,adj_y)) return;
    out[0] = float(sign * (adj_x - x));
    out[1] = float(sign * (adj_y - y));
    out[2] = 1.f;
  });
}
