// Apple GCD 並列 Deflate による高速・完全可逆な標準 PNG ライター（libz のみ使用）
#pragma once
#include "parallel.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>
#include <zlib.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

static inline void put_be32(uint8_t *dst, uint32_t v) {
  dst[0] = uint8_t((v >> 24) & 0xFF);
  dst[1] = uint8_t((v >> 16) & 0xFF);
  dst[2] = uint8_t((v >> 8) & 0xFF);
  dst[3] = uint8_t(v & 0xFF);
}

static void append_png_chunk(std::vector<uint8_t> &out, const char tag[4],
                             const uint8_t *data, size_t len) {
  const size_t base = out.size();
  out.resize(base + 12 + len);
  put_be32(out.data() + base, uint32_t(len));
  std::memcpy(out.data() + base + 4, tag, 4);
  if (len > 0)
    std::memcpy(out.data() + base + 8, data, len);
  uLong crc = crc32(0L, Z_NULL, 0);
  crc = crc32(crc, out.data() + base + 4, uInt(4 + len));
  put_be32(out.data() + base + 8 + len, uint32_t(crc));
}

extern "C" int write_png_fast(const char *path, const uint8_t *rgb, int width,
                              int height) {
  if (!path || !rgb || width < 1 || height < 1)
    return -1;

  const size_t row_bytes = size_t(width) * 3;
  const size_t filt_stride = row_bytes + 1;
  const int n_strips =
      (width * height >= 65536) ? std::min(8, std::max(1, height / 48)) : 1;
  const int rows_per_strip = (height + n_strips - 1) / n_strips;

  struct StripOut {
    std::vector<uint8_t> deflated;
    uLong adler;
    size_t raw_len;
    int err;
  };
  std::vector<StripOut> strips(static_cast<size_t>(n_strips));

  struct PngCtx {
    const uint8_t *rgb;
    int width, height, rows_per_strip, n_strips;
    size_t row_bytes, filt_stride;
    StripOut *strips;
  };
  PngCtx ctx{rgb,       width,     height,     rows_per_strip,
             n_strips,  row_bytes, filt_stride, strips.data()};

  auto compress_strip = [](const PngCtx &c, size_t idx) {
    const int y0 = int(idx) * c.rows_per_strip;
    const int y1 = std::min(y0 + c.rows_per_strip, c.height);
    StripOut &so = c.strips[idx];
    so.err = 0;
    if (y0 >= y1) {
      so.adler = adler32(0L, Z_NULL, 0);
      so.raw_len = 0;
      return;
    }
    const int nrows = y1 - y0;
    const size_t raw_len = size_t(nrows) * c.filt_stride;
    so.raw_len = raw_len;

    // PNG Sub フィルタ (type=1): 行間で独立かつ高圧縮・高速
    std::vector<uint8_t> filtered(raw_len);
    for (int r = 0; r < nrows; ++r) {
      const uint8_t *src = c.rgb + size_t(y0 + r) * c.row_bytes;
      uint8_t *dst = filtered.data() + size_t(r) * c.filt_stride;
      dst[0] = 1; // Sub filter
      dst[1] = src[0];
      dst[2] = src[1];
      dst[3] = src[2];
      uint8_t *out = dst + 4;
      for (size_t x = 3; x < c.row_bytes; ++x)
        out[x - 3] = uint8_t(src[x] - src[x - 3]);
    }

    so.adler = adler32(adler32(0L, Z_NULL, 0), filtered.data(), uInt(raw_len));

    z_stream zs{};
    // raw deflate (-15), level=1 (高速・完全可逆)
    if (deflateInit2(&zs, 1, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
      so.err = -1;
      return;
    }
    const bool is_last = (int(idx) == c.n_strips - 1) || (y1 >= c.height);
    const uLong bound = deflateBound(&zs, uLong(raw_len)) + 16;
    so.deflated.resize(bound);
    zs.next_in = filtered.data();
    zs.avail_in = uInt(raw_len);
    zs.next_out = so.deflated.data();
    zs.avail_out = uInt(so.deflated.size());
    int ret = deflate(&zs, is_last ? Z_FINISH : Z_SYNC_FLUSH);
    if ((is_last && ret != Z_STREAM_END) || (!is_last && ret != Z_OK)) {
      so.err = -2;
      deflateEnd(&zs);
      return;
    }
    so.deflated.resize(zs.total_out);
    deflateEnd(&zs);
  };

#ifdef __APPLE__
  if (n_strips > 1) {
    struct Bridge {
      const PngCtx *ctx;
      decltype(compress_strip) fn;
    };
    Bridge br{&ctx, compress_strip};
    raster_apply(size_t(n_strips),
                     &br, [](void *p, size_t idx) {
                       const auto *b = static_cast<const Bridge *>(p);
                       b->fn(*b->ctx, idx);
                     });
  } else
#endif
  {
    for (int strip = 0; strip < n_strips; ++strip)
      compress_strip(ctx, strip);
  }

  size_t total_deflated = 0;
  uLong combined_adler = adler32(0L, Z_NULL, 0);
  for (int i = 0; i < n_strips; ++i) {
    if (strips[i].err != 0)
      return -1;
    if (strips[i].raw_len == 0)
      continue;
    total_deflated += strips[i].deflated.size();
    combined_adler = adler32_combine(combined_adler, strips[i].adler,
                                     z_off_t(strips[i].raw_len));
  }

  // zlib ストリーム組み立て: 2B header (0x78 0x01) + 各ストリップ + 4B adler32
  std::vector<uint8_t> idat;
  idat.reserve(2 + total_deflated + 4);
  idat.push_back(0x78);
  idat.push_back(0x01);
  for (int i = 0; i < n_strips; ++i) {
    if (!strips[i].deflated.empty())
      idat.insert(idat.end(), strips[i].deflated.begin(),
                  strips[i].deflated.end());
  }
  uint8_t adler_be[4];
  put_be32(adler_be, uint32_t(combined_adler));
  idat.insert(idat.end(), adler_be, adler_be + 4);

  // 完全な PNG ファイル組み立て
  std::vector<uint8_t> png;
  png.reserve(8 + 25 + 12 + idat.size() + 12);
  static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  png.insert(png.end(), sig, sig + 8);
  uint8_t ihdr[13];
  put_be32(ihdr, uint32_t(width));
  put_be32(ihdr + 4, uint32_t(height));
  ihdr[8] = 8;  // bit depth
  ihdr[9] = 2;  // RGB
  ihdr[10] = 0; // deflate
  ihdr[11] = 0; // adaptive filter
  ihdr[12] = 0; // non-interlaced
  append_png_chunk(png, "IHDR", ihdr, 13);
  append_png_chunk(png, "IDAT", idat.data(), idat.size());
  append_png_chunk(png, "IEND", nullptr, 0);

  FILE *fp = std::fopen(path, "wb");
  if (!fp)
    return -1;
  const size_t written = std::fwrite(png.data(), 1, png.size(), fp);
  const int closed = std::fclose(fp);
  return (written == png.size() && closed == 0) ? 0 : -1;
}

// 任意のバイト列を並列 Deflate で標準 RFC 1950 zlib ストリームへ圧縮する（zlib.decompress 100% 互換）。
// dst_cap が不足した場合は -2 を返す。
extern "C" int zlib_compress_fast(const uint8_t *src, size_t src_len,
                                  uint8_t *dst, size_t dst_cap,
                                  size_t *out_len) {
  if ((!src && src_len > 0) || !dst || !out_len || dst_cap < 16)
    return -1;
  try {
    const int n_chunks =
        (src_len >= 131072)
            ? int(std::min<size_t>(12, std::max<size_t>(1, src_len / 131072)))
            : 1;
    const size_t chunk_size = (src_len + size_t(n_chunks) - 1) / size_t(n_chunks);

    struct ChunkOut {
      std::vector<uint8_t> deflated;
      uLong adler = 1;
      size_t raw_len = 0;
      int err = 0;
    };
    std::vector<ChunkOut> chunks(static_cast<size_t>(n_chunks));

    struct ZlibCtx {
      const uint8_t *src;
      size_t src_len, chunk_size;
      int n_chunks;
      ChunkOut *chunks;
    };
    ZlibCtx ctx{src, src_len, chunk_size, n_chunks, chunks.data()};

    auto run_chunk = [](const ZlibCtx &c, size_t idx) {
      const size_t off = idx * c.chunk_size;
      ChunkOut &co = c.chunks[idx];
      co.err = 0;
      if (off >= c.src_len && c.src_len > 0) {
        co.adler = adler32(0L, Z_NULL, 0);
        co.raw_len = 0;
        return;
      }
      const size_t len = (c.src_len == 0) ? 0 : std::min(c.chunk_size, c.src_len - off);
      if (len > size_t(std::numeric_limits<uInt>::max()) - 1024) {
        co.err = -1;
        return;
      }
      const uint8_t *ptr = (len > 0) ? (c.src + off) : nullptr;
      co.raw_len = len;
      co.adler = adler32(adler32(0L, Z_NULL, 0), ptr, uInt(len));

      z_stream zs{};
      if (deflateInit2(&zs, 1, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) !=
          Z_OK) {
        co.err = -1;
        return;
      }
      try {
        const bool is_last =
            (int(idx) == c.n_chunks - 1) || (off + len >= c.src_len);
        const uLong bound = deflateBound(&zs, uLong(len)) + 16;
        co.deflated.resize(bound);
        zs.next_in = const_cast<Bytef *>(ptr);
        zs.avail_in = uInt(len);
        zs.next_out = co.deflated.data();
        zs.avail_out = uInt(co.deflated.size());
        int ret = deflate(&zs, is_last ? Z_FINISH : Z_SYNC_FLUSH);
        if ((is_last && ret != Z_STREAM_END) || (!is_last && ret != Z_OK)) {
          co.err = -2;
          deflateEnd(&zs);
          return;
        }
        co.deflated.resize(zs.total_out);
      } catch (const std::bad_alloc &) {
        co.err = -1;
      }
      deflateEnd(&zs);
    };

#ifdef __APPLE__
    if (n_chunks > 1) {
      struct Bridge {
        const ZlibCtx *ctx;
        decltype(run_chunk) fn;
      };
      Bridge br{&ctx, run_chunk};
      raster_apply(size_t(n_chunks), &br, [](void *p, size_t idx) {
        const auto *b = static_cast<const Bridge *>(p);
        b->fn(*b->ctx, idx);
      });
    } else
#endif
    {
      for (int i = 0; i < n_chunks; ++i)
        run_chunk(ctx, size_t(i));
    }

    size_t total_deflated = 0;
    uLong combined_adler = adler32(0L, Z_NULL, 0);
    for (int i = 0; i < n_chunks; ++i) {
      if (chunks[i].err != 0)
        return -1;
      if (chunks[i].raw_len == 0 && src_len > 0)
        continue;
      total_deflated += chunks[i].deflated.size();
      if (chunks[i].raw_len > 0)
        combined_adler = adler32_combine(combined_adler, chunks[i].adler,
                                         z_off_t(chunks[i].raw_len));
    }

    const size_t need = 2 + total_deflated + 4;
    if (need > dst_cap)
      return -2;
    dst[0] = 0x78;
    dst[1] = 0x01;
    size_t pos = 2;
    for (int i = 0; i < n_chunks; ++i) {
      const auto &d = chunks[i].deflated;
      if (!d.empty()) {
        std::memcpy(dst + pos, d.data(), d.size());
        pos += d.size();
      }
    }
    put_be32(dst + pos, uint32_t(combined_adler));
    *out_len = pos + 4;
    return 0;
  } catch (const std::bad_alloc &) {
    return -1;
  }
}
