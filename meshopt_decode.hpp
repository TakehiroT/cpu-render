#pragma once
// Self-contained C++17 decoder for glTF EXT_meshopt_compression:
//   - ATTRIBUTES (vertex buffer v0 / v1)
//   - TRIANGLES  (index buffer v0 / v1)
//   - INDICES    (index sequence v0 / v1)
//   - Filters: OCTAHEDRAL (4/8B), QUATERNION (8B), EXPONENTIAL (4B float)
// Zero external dependencies; compiled into libraster.so with -Wall -Wextra -pedantic.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace meshopt {

inline uint8_t unzigzag8(uint8_t v) {
  return static_cast<uint8_t>(-(v & 1) ^ (v >> 1));
}
inline uint16_t unzigzag16(uint16_t v) {
  return static_cast<uint16_t>(-static_cast<int16_t>(v & 1) ^ (v >> 1));
}
inline uint32_t unzigzag32(uint32_t v) {
  return static_cast<uint32_t>(-static_cast<int32_t>(v & 1) ^ (v >> 1));
}

inline const uint8_t *decode_vbyte(const uint8_t *data, const uint8_t *end,
                                   uint32_t &out) {
  if (data >= end) return nullptr;
  uint32_t lead = *data++;
  if (lead < 128) {
    out = lead;
    return data;
  }
  uint32_t result = lead & 127;
  uint32_t shift = 7;
  for (;;) {
    if (data >= end || shift >= 32) return nullptr;
    uint32_t group = *data++;
    result |= (group & 127) << shift;
    shift += 7;
    if (group < 128) break;
  }
  out = result;
  return data;
}

inline size_t get_vertex_block_size(size_t vertex_size) {
  size_t result = 8192 / vertex_size;
  result &= ~size_t(15);
  return result < 256 ? result : 256;
}

inline const uint8_t *decode_bytes_group(const uint8_t *data,
                                         const uint8_t *end, uint8_t *buffer,
                                         int bitslog2) {
  auto next = [&](int bits, uint8_t encv) -> uint8_t {
    uint8_t enc = bits == 8 ? encv : static_cast<uint8_t>(encv & ((1u << bits) - 1u));
    return enc == static_cast<uint8_t>((1u << bits) - 1u) ? 0 : enc;
  };
  switch (bitslog2) {
    case 0:
      std::memset(buffer, 0, 16);
      return data;
    case 1: {
      if (end - data < 4) return nullptr;
      const uint8_t *data_var = data + 4;
      for (int i = 0; i < 4; ++i) {
        uint8_t byte = data[i];
        for (int j = 0; j < 4; ++j) {
          uint8_t enc = (byte >> (6 - j * 2)) & 3u;
          if (enc == 3u) {
            if (data_var >= end) return nullptr;
            buffer[i * 4 + j] = *data_var++;
          } else {
            buffer[i * 4 + j] = next(2, enc);
          }
        }
      }
      return data_var;
    }
    case 2: {
      if (end - data < 8) return nullptr;
      const uint8_t *data_var = data + 8;
      for (int i = 0; i < 8; ++i) {
        uint8_t byte = data[i];
        uint8_t hi = (byte >> 4) & 15u;
        uint8_t lo = byte & 15u;
        if (hi == 15u) {
          if (data_var >= end) return nullptr;
          buffer[i * 2 + 0] = *data_var++;
        } else {
          buffer[i * 2 + 0] = hi;
        }
        if (lo == 15u) {
          if (data_var >= end) return nullptr;
          buffer[i * 2 + 1] = *data_var++;
        } else {
          buffer[i * 2 + 1] = lo;
        }
      }
      return data_var;
    }
    case 3:
      if (end - data < 16) return nullptr;
      std::memcpy(buffer, data, 16);
      return data + 16;
    default:
      return nullptr;
  }
}

inline const uint8_t *decode_bytes(const uint8_t *data, const uint8_t *end,
                                   uint8_t *buffer, size_t buffer_size) {
  if (buffer_size % 16 != 0) return nullptr;
  size_t header_size = ((buffer_size / 16) + 3) / 4;
  if (static_cast<size_t>(end - data) < header_size) return nullptr;
  const uint8_t *header = data;
  data += header_size;
  for (size_t i = 0; i < buffer_size; i += 16) {
    size_t gi = i / 16;
    int bitslog2 = (header[gi / 4] >> ((gi % 4) * 2)) & 3;
    data = decode_bytes_group(data, end, buffer + i, bitslog2);
    if (!data) return nullptr;
  }
  return data;
}

inline const uint8_t *decode_vertex_block(const uint8_t *data,
                                          const uint8_t *end,
                                          uint8_t *vertex_data,
                                          size_t vertex_count,
                                          size_t vertex_size,
                                          uint8_t last_vertex[256],
                                          int version) {
  if (vertex_count == 0 || vertex_count > 256 || vertex_size > 256)
    return nullptr;
  uint8_t buffer[256];
  uint8_t transposed[8192];
  size_t vertex_count_aligned = (vertex_count + 15) & ~size_t(15);

  int channels = version == 0 ? 1 : 0;
  if (version == 1) {
    if (data >= end) return nullptr;
    uint8_t mode = *data++;
    channels = (mode == 0) ? 1 : 0;
    if (mode != 0) return nullptr; // only standard byte-delta v0/v1 channel mode
  }
  (void)channels;

  for (size_t k = 0; k < vertex_size; ++k) {
    data = decode_bytes(data, end, buffer, vertex_count_aligned);
    if (!data) return nullptr;
    uint8_t v = last_vertex[k];
    for (size_t i = 0; i < vertex_count; ++i) {
      v = static_cast<uint8_t>(v + unzigzag8(buffer[i]));
      transposed[i * vertex_size + k] = v;
    }
    last_vertex[k] = v;
  }
  std::memcpy(vertex_data, transposed, vertex_count * vertex_size);
  return data;
}

inline int decode_vertex_buffer(uint8_t *destination, size_t vertex_count,
                                size_t vertex_size, const uint8_t *buffer,
                                size_t buffer_size) {
  if (vertex_size == 0 || vertex_size > 256 || (vertex_size % 4) != 0) return -1;
  constexpr size_t kTailMaxSize = 32;
  size_t tail_size = vertex_size < kTailMaxSize ? kTailMaxSize : vertex_size;
  if (buffer_size < 1 + tail_size) return -2;

  const uint8_t *data = buffer;
  const uint8_t *end = buffer + buffer_size;
  uint8_t header = *data++;
  if ((header & 0xf0u) != 0xa0u) return -2;
  int version = header & 0x0fu;
  if (version > 1) return -2;

  uint8_t last_vertex[256]{};
  std::memcpy(last_vertex, end - vertex_size, vertex_size);
  const uint8_t *data_end = end - tail_size;

  size_t block_size = get_vertex_block_size(vertex_size);
  size_t offset = 0;
  while (offset < vertex_count) {
    size_t block = std::min(block_size, vertex_count - offset);
    data = decode_vertex_block(data, data_end, destination + offset * vertex_size,
                               block, vertex_size, last_vertex, version);
    if (!data) return -3;
    offset += block;
  }
  return data == data_end ? 0 : -4;
}

inline int decode_index_buffer(uint8_t *destination, size_t index_count,
                               size_t index_size, const uint8_t *buffer,
                               size_t buffer_size) {
  if (index_count % 3 != 0 || (index_size != 2 && index_size != 4)) return -1;
  if (buffer_size < 1 + 16) return -2;

  uint8_t header = buffer[0];
  if ((header & 0xf0u) != 0xe0u) return -2;
  int version = header & 0x0fu;
  if (version > 1) return -2;

  const uint8_t *data = buffer + 1;
  const uint8_t *codeaux_table = buffer + buffer_size - 16;
  const uint8_t *code = data;
  const uint8_t *data_ptr = data + index_count / 3;
  if (data_ptr > codeaux_table) return -2;

  uint32_t edgefifo[16][2]{};
  size_t edgefifooffset = 0;
  uint32_t vertexfifo[16]{};
  size_t vertexfifooffset = 0;

  auto push_edge = [&](uint32_t a, uint32_t b) {
    edgefifo[edgefifooffset][0] = a;
    edgefifo[edgefifooffset][1] = b;
    edgefifooffset = (edgefifooffset + 1) & 15;
  };
  auto push_vertex = [&](uint32_t v) {
    vertexfifo[vertexfifooffset] = v;
    vertexfifooffset = (vertexfifooffset + 1) & 15;
  };

  uint32_t next = 0;
  uint32_t last = 0;
  int fecmax = version >= 1 ? 13 : 15;

  auto decode_index_val = [&](uint32_t &out) -> bool {
    uint32_t v = 0;
    data_ptr = decode_vbyte(data_ptr, codeaux_table, v);
    if (!data_ptr) return false;
    uint32_t d = unzigzag32(v);
    last += d;
    out = last;
    return true;
  };

  auto write_tri = [&](size_t i, uint32_t a, uint32_t b, uint32_t c) {
    if (index_size == 2) {
      uint16_t *dst = reinterpret_cast<uint16_t *>(destination) + i;
      dst[0] = static_cast<uint16_t>(a);
      dst[1] = static_cast<uint16_t>(b);
      dst[2] = static_cast<uint16_t>(c);
    } else {
      uint32_t *dst = reinterpret_cast<uint32_t *>(destination) + i;
      dst[0] = a;
      dst[1] = b;
      dst[2] = c;
    }
  };

  for (size_t i = 0; i < index_count; i += 3) {
    uint8_t codetri = *code++;
    if (codetri < 0xf0u) {
      int fe = codetri >> 4;
      size_t eidx = (edgefifooffset - 1 - static_cast<size_t>(fe)) & 15;
      uint32_t a = edgefifo[eidx][0];
      uint32_t b = edgefifo[eidx][1];
      int fec = codetri & 15;
      uint32_t c = 0;
      if (fec < fecmax) {
        c = (fec == 0) ? next++
                       : vertexfifo[(vertexfifooffset - 1 - static_cast<size_t>(fec)) & 15];
        if (fec == 0) push_vertex(c);
      } else {
        if (fec != 15) {
          c = last + static_cast<uint32_t>(fec - (fec ^ 3));
          last = c;
        } else {
          if (!decode_index_val(c)) return -3;
        }
        push_vertex(c);
      }
      write_tri(i, a, b, c);
      push_edge(c, b);
      push_edge(a, c);
    } else {
      if (codetri < 0xfeu) {
        uint8_t codeaux = codeaux_table[codetri & 15];
        int feb = codeaux >> 4;
        int fec = codeaux & 15;
        uint32_t a = next++;
        uint32_t b = (feb == 0) ? next : vertexfifo[(vertexfifooffset - static_cast<size_t>(feb)) & 15];
        int feb0 = (feb == 0) ? 1 : 0;
        next += static_cast<uint32_t>(feb0);
        uint32_t c = (fec == 0) ? next : vertexfifo[(vertexfifooffset - static_cast<size_t>(fec)) & 15];
        int fec0 = (fec == 0) ? 1 : 0;
        next += static_cast<uint32_t>(fec0);
        write_tri(i, a, b, c);
        push_vertex(a);
        if (feb0) push_vertex(b);
        if (fec0) push_vertex(c);
        push_edge(b, a);
        push_edge(c, b);
        push_edge(a, c);
      } else {
        if (data_ptr >= codeaux_table) return -3;
        uint8_t codeaux = *data_ptr++;
        int fea = (codetri == 0xfeu) ? 0 : 15;
        int feb = codeaux >> 4;
        int fec = codeaux & 15;
        if (fea == 0 && feb == 0 && fec == 0) {
          next = 0;
          last = 0;
          continue; // reset marker (rare; does not happen in standard glTF)
        }
        uint32_t a = 0, b = 0, c = 0;
        if (fea == 0) {
          a = next++;
        } else {
          if (!decode_index_val(a)) return -3;
        }
        if (feb == 0) {
          b = next++;
        } else if (feb < 15) {
          b = vertexfifo[(vertexfifooffset - static_cast<size_t>(feb)) & 15];
        } else {
          if (!decode_index_val(b)) return -3;
        }
        if (fec == 0) {
          c = next++;
        } else if (fec < 15) {
          c = vertexfifo[(vertexfifooffset - static_cast<size_t>(fec)) & 15];
        } else {
          if (!decode_index_val(c)) return -3;
        }
        write_tri(i, a, b, c);
        if (fea == 0 || fea == 15) push_vertex(a);
        if (feb == 0 || feb == 15) push_vertex(b);
        if (fec == 0 || fec == 15) push_vertex(c);
        push_edge(b, a);
        push_edge(c, b);
        push_edge(a, c);
      }
    }
  }
  return data_ptr == codeaux_table ? 0 : -4;
}

inline int decode_index_sequence(uint8_t *destination, size_t index_count,
                                 size_t index_size, const uint8_t *buffer,
                                 size_t buffer_size) {
  if (index_size != 2 && index_size != 4) return -1;
  if (buffer_size < 1 + 4) return -2;
  uint8_t header = buffer[0];
  if ((header & 0xf0u) != 0xd0u) return -2;
  if ((header & 0x0fu) > 1) return -2;

  const uint8_t *data = buffer + 1;
  const uint8_t *end = buffer + buffer_size - 4;
  uint32_t baseline = 0;
  std::memcpy(&baseline, end, 4);
  uint32_t last[2] = {baseline, baseline};

  for (size_t i = 0; i < index_count; ++i) {
    uint32_t v = 0;
    data = decode_vbyte(data, end, v);
    if (!data) return -3;
    uint32_t current = last[v & 1u] + unzigzag32(v >> 1);
    last[v & 1u] = current;
    if (index_size == 2) {
      reinterpret_cast<uint16_t *>(destination)[i] = static_cast<uint16_t>(current);
    } else {
      reinterpret_cast<uint32_t *>(destination)[i] = current;
    }
  }
  return data == end ? 0 : -4;
}

inline void decode_filter_oct(uint8_t *data, size_t count, size_t stride) {
  if (stride == 4) {
    int8_t *p = reinterpret_cast<int8_t *>(data);
    for (size_t i = 0; i < count; ++i, p += 4) {
      float x = static_cast<float>(p[0]);
      float y = static_cast<float>(p[1]);
      float one = static_cast<float>(p[2]);
      float z = one - std::fabs(x) - std::fabs(y);
      float t = z < 0.f ? -z : 0.f;
      x += (x >= 0.f) ? -t : t;
      y += (y >= 0.f) ? -t : t;
      float len = std::sqrt(x * x + y * y + z * z);
      float s = len > 0.f ? 127.f / len : 0.f;
      p[0] = static_cast<int8_t>(std::lround(x * s));
      p[1] = static_cast<int8_t>(std::lround(y * s));
      p[2] = static_cast<int8_t>(std::lround(z * s));
    }
  } else if (stride == 8) {
    int16_t *p = reinterpret_cast<int16_t *>(data);
    for (size_t i = 0; i < count; ++i, p += 4) {
      float x = static_cast<float>(p[0]);
      float y = static_cast<float>(p[1]);
      float one = static_cast<float>(p[2]);
      float z = one - std::fabs(x) - std::fabs(y);
      float t = z < 0.f ? -z : 0.f;
      x += (x >= 0.f) ? -t : t;
      y += (y >= 0.f) ? -t : t;
      float len = std::sqrt(x * x + y * y + z * z);
      float s = len > 0.f ? 32767.f / len : 0.f;
      p[0] = static_cast<int16_t>(std::lround(x * s));
      p[1] = static_cast<int16_t>(std::lround(y * s));
      p[2] = static_cast<int16_t>(std::lround(z * s));
    }
  }
}

inline void decode_filter_quat(uint8_t *data, size_t count, size_t stride) {
  if (stride != 8) return;
  int16_t *p = reinterpret_cast<int16_t *>(data);
  const float kScale = 1.f / std::sqrt(2.f);
  for (size_t i = 0; i < count; ++i, p += 4) {
    int sf = p[3] | 3;
    int maxc = p[3] & 3;
    float s = kScale / static_cast<float>(sf);
    float x = static_cast<float>(p[0]) * s;
    float y = static_cast<float>(p[1]) * s;
    float z = static_cast<float>(p[2]) * s;
    float w = std::sqrt(std::max(0.f, 1.f - x * x - y * y - z * z));
    int16_t rx = static_cast<int16_t>(std::lround(x * 32767.f));
    int16_t ry = static_cast<int16_t>(std::lround(y * 32767.f));
    int16_t rz = static_cast<int16_t>(std::lround(z * 32767.f));
    int16_t rw = static_cast<int16_t>(std::lround(w * 32767.f));
    p[(maxc + 1) & 3] = rx;
    p[(maxc + 2) & 3] = ry;
    p[(maxc + 3) & 3] = rz;
    p[maxc] = rw;
  }
}

inline void decode_filter_exp(uint8_t *data, size_t count, size_t stride) {
  size_t count4 = (count * stride) / 4;
  uint32_t *p = reinterpret_cast<uint32_t *>(data);
  for (size_t i = 0; i < count4; ++i) {
    uint32_t v = p[i];
    int32_t e = static_cast<int32_t>(v) >> 24;
    int32_t m = static_cast<int32_t>(v << 8) >> 8;
    float f = std::ldexp(static_cast<float>(m), e);
    std::memcpy(&p[i], &f, 4);
  }
}

} // namespace meshopt

// mode: 0=ATTRIBUTES, 1=TRIANGLES, 2=INDICES
// filter: 0=NONE, 1=OCTAHEDRAL, 2=QUATERNION, 3=EXPONENTIAL
extern "C" int meshopt_decode_buffer_view(uint8_t *dst, size_t count,
                                          size_t stride, const uint8_t *src,
                                          size_t src_size, int mode,
                                          int filter) {
  int rc = -1;
  if (mode == 0) {
    rc = meshopt::decode_vertex_buffer(dst, count, stride, src, src_size);
  } else if (mode == 1) {
    rc = meshopt::decode_index_buffer(dst, count, stride, src, src_size);
  } else if (mode == 2) {
    rc = meshopt::decode_index_sequence(dst, count, stride, src, src_size);
  }
  if (rc != 0) return rc;
  if (filter == 1) meshopt::decode_filter_oct(dst, count, stride);
  else if (filter == 2) meshopt::decode_filter_quat(dst, count, stride);
  else if (filter == 3) meshopt::decode_filter_exp(dst, count, stride);
  return 0;
}
