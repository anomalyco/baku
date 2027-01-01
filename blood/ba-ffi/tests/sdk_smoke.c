/* The smoke test of the released SDK, built against the extracted archive by
 * tools/release-build-lib.sh and tools/release-build-lib.ps1. Run it in an
 * empty directory. It needs no GPU.
 *
 *   sdk_smoke          a scene round trip through a .blend file
 *   sdk_smoke render   also a 64x64, 4-sample CPU render with the worker the
 *                      SDK ships, named by no argument and no environment
 *                      variable, and a check of every decoded pixel */
#include <baku.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(call) do { BaStatus s_ = (call); if (s_ != BA_OK) { \
  fprintf(stderr, "%s: %d: %s\n", #call, s_, ba_last_error()); return 1; \
} } while (0)
#define REQUIRE(ok, why) do { if (!(ok)) { fprintf(stderr, "sdk.exr: %s\n", why); return 1; } } while (0)

enum { SIZE = 64, SAMPLES = 4 };

/* RFC 1951 inflate: the SDK brings no image library, and the worker's EXR is
 * zip-compressed. */
typedef struct {
  const uint8_t *in;
  size_t size, pos;
  uint32_t bits;
  int count, bad;
  uint8_t *out;
  size_t capacity, length;
} Stream;

typedef struct {
  uint16_t count[16], symbol[288];
} Huffman;

static uint32_t take(Stream *s, int need) {
  while (s->count < need) {
    if (s->pos == s->size) {
      s->bad = 1;
      return 0;
    }
    s->bits |= (uint32_t)s->in[s->pos++] << s->count;
    s->count += 8;
  }
  uint32_t value = s->bits & ((1u << need) - 1);
  s->bits >>= need;
  s->count -= need;
  return value;
}

/* Canonical codes from their lengths. Negative: more codes than the lengths allow. */
static int build(Huffman *h, const uint8_t *lengths, int n) {
  uint16_t offset[16];
  int left = 1;
  memset(h->count, 0, sizeof h->count);
  for (int i = 0; i < n; i++) h->count[lengths[i]]++;
  for (int len = 1; len < 16; len++) {
    left = (left << 1) - h->count[len];
    if (left < 0) return left;
  }
  offset[1] = 0;
  for (int len = 1; len < 15; len++) offset[len + 1] = (uint16_t)(offset[len] + h->count[len]);
  for (int i = 0; i < n; i++)
    if (lengths[i]) h->symbol[offset[lengths[i]]++] = (uint16_t)i;
  return left;
}

static int decode(Stream *s, const Huffman *h) {
  int code = 0, first = 0, index = 0;
  for (int len = 1; len < 16 && !s->bad; len++) {
    code |= (int)take(s, 1);
    int count = h->count[len];
    if (code - count < first) return h->symbol[index + (code - first)];
    index += count;
    first = (first + count) << 1;
    code <<= 1;
  }
  s->bad = 1;
  return 0;
}

static void block(Stream *s, const Huffman *literal, const Huffman *distance) {
  static const uint16_t length_base[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27,
      31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
  static const uint8_t length_extra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3,
      3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
  static const uint16_t distance_base[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129,
      193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
  static const uint8_t distance_extra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,
      8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
  while (!s->bad) {
    int symbol = decode(s, literal);
    if (s->bad || symbol == 256) return;
    if (symbol < 256) {
      if (s->length == s->capacity) break;
      s->out[s->length++] = (uint8_t)symbol;
      continue;
    }
    symbol -= 257;
    if (symbol >= 29) break;
    size_t length = length_base[symbol] + take(s, length_extra[symbol]);
    int code = decode(s, distance);
    if (s->bad || code >= 30) break;
    size_t back = distance_base[code] + take(s, distance_extra[code]);
    if (s->bad || back > s->length || length > s->capacity - s->length) break;
    for (; length; length--, s->length++) s->out[s->length] = s->out[s->length - back];
  }
  s->bad = 1;
}

/* A zlib stream that must fill out[0..capacity) exactly and match its Adler-32. */
static int inflate_zlib(const uint8_t *in, size_t size, uint8_t *out, size_t capacity) {
  static const uint8_t order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
  if (size < 6 || (in[0] & 15) != 8 || ((in[0] << 8) | in[1]) % 31 || (in[1] & 32)) return 0;
  Stream s = {in + 2, size - 6, 0, 0, 0, 0, out, capacity, 0};
  Huffman literal, distance;
  uint8_t lengths[320];
  for (int last = 0; !last && !s.bad;) {
    last = (int)take(&s, 1);
    uint32_t type = take(&s, 2);
    if (type == 0) {
      s.bits = 0;
      s.count = 0;
      if (s.size - s.pos < 4) return 0;
      size_t n = s.in[s.pos] | (size_t)s.in[s.pos + 1] << 8;
      if ((n ^ 0xffff) != (s.in[s.pos + 2] | (size_t)s.in[s.pos + 3] << 8)) return 0;
      s.pos += 4;
      if (n > s.size - s.pos || n > s.capacity - s.length) return 0;
      memcpy(s.out + s.length, s.in + s.pos, n);
      s.pos += n;
      s.length += n;
    } else if (type == 1) {
      for (int i = 0; i < 288; i++) lengths[i] = (uint8_t)(i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8);
      build(&literal, lengths, 288);
      memset(lengths, 5, 30);
      build(&distance, lengths, 30);
      block(&s, &literal, &distance);
    } else if (type == 2) {
      int literals = (int)take(&s, 5) + 257, distances = (int)take(&s, 5) + 1;
      int codes = (int)take(&s, 4) + 4, index = 0;
      if (literals > 286 || distances > 30) return 0;
      memset(lengths, 0, sizeof lengths);
      for (int i = 0; i < codes; i++) lengths[order[i]] = (uint8_t)take(&s, 3);
      if (s.bad || build(&literal, lengths, 19)) return 0;
      while (index < literals + distances) {
        int symbol = decode(&s, &literal), repeat = 1;
        uint8_t length = (uint8_t)symbol;
        if (symbol == 16) {
          if (!index) return 0;
          length = lengths[index - 1];
          repeat = 3 + (int)take(&s, 2);
        } else if (symbol > 16) {
          length = 0;
          repeat = symbol == 17 ? 3 + (int)take(&s, 3) : 11 + (int)take(&s, 7);
        }
        if (s.bad || repeat > literals + distances - index) return 0;
        while (repeat--) lengths[index++] = length;
      }
      if (!lengths[256] || build(&literal, lengths, literals) < 0 ||
          build(&distance, lengths + literals, distances) < 0) return 0;
      block(&s, &literal, &distance);
    } else {
      return 0;
    }
  }
  uint32_t a = 1, b = 0;
  for (size_t i = 0; i < s.length; i++) {
    a = (a + out[i]) % 65521;
    b = (b + a) % 65521;
  }
  const uint8_t *sum = in + size - 4;
  return !s.bad && s.length == capacity &&
         (b << 16 | a) == ((uint32_t)sum[0] << 24 | (uint32_t)sum[1] << 16 | (uint32_t)sum[2] << 8 | sum[3]);
}

static uint32_t u32(const uint8_t *p) {
  return p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

/* A single-part scanline OpenEXR file of SIZE x SIZE float A, B, G, R: every
 * sample finite, every pixel covered, and not one flat colour. */
static int check_exr(const char *path) {
  static uint8_t file[1 << 20], packed[16 * SIZE * 16], rows[16 * SIZE * 16];
  FILE *f = fopen(path, "rb");
  REQUIRE(f, "the worker wrote no image");
  size_t size = fread(file, 1, sizeof file, f);
  fclose(f);
  REQUIRE(size > 8 && size < sizeof file, "unexpected file size");
  REQUIRE(u32(file) == 0x01312f76 && (u32(file + 4) & 0x1aff) == 2, "not a scanline OpenEXR 2 file");

  size_t pos = 8;
  int compression = -1, window = 0, channels = 0;
  for (;;) {
    const uint8_t *name = file + pos, *end = memchr(name, 0, size - pos);
    REQUIRE(end, "truncated header");
    if (end == name) break;
    const uint8_t *type = end + 1, *type_end = memchr(type, 0, size - (size_t)(type - file));
    REQUIRE(type_end && size - (size_t)(type_end + 1 - file) >= 4, "truncated attribute");
    const uint8_t *value = type_end + 5;
    size_t length = u32(type_end + 1);
    REQUIRE(length <= size - (size_t)(value - file), "truncated attribute value");
    if (!strcmp((const char *)name, "compression") && length == 1) compression = value[0];
    if (!strcmp((const char *)name, "dataWindow") && length == 16)
      window = !u32(value) && !u32(value + 4) && u32(value + 8) == SIZE - 1 && u32(value + 12) == SIZE - 1;
    if (!strcmp((const char *)name, "channels")) {
      /* name, pixel type (2 is FLOAT), flags and both samplings: 18 bytes. */
      static const char expected[] = "ABGR";
      for (const uint8_t *c = value; c + 18 <= value + length && c[0] && channels < 5; c += 18, channels++)
        REQUIRE(channels < 4 && c[0] == expected[channels] && !c[1] && u32(c + 2) == 2 &&
                u32(c + 10) == 1 && u32(c + 14) == 1, "expected float A, B, G, R channels");
    }
    pos = (size_t)(value - file) + length;
  }
  pos++;
  int lines = compression == 3 ? 16 : 1;
  REQUIRE(compression == 0 || compression == 2 || compression == 3, "expected no or zip compression");
  REQUIRE(window && channels == 4, "expected a 64x64 RGBA image");
  REQUIRE(size - pos >= 8 * (size_t)(SIZE / lines), "truncated offset table");
  pos += 8 * (size_t)(SIZE / lines);

  size_t row = 16 * SIZE, lit = 0;
  float low = INFINITY, high = -INFINITY;
  for (int y = 0; y < SIZE; y += lines) {
    REQUIRE(size - pos >= 8, "truncated chunk");
    size_t raw = row * (size_t)lines, stored = u32(file + pos + 4);
    REQUIRE((int)u32(file + pos) == y && stored <= size - pos - 8 && stored <= raw, "unexpected chunk");
    const uint8_t *data = file + pos + 8;
    pos += 8 + stored;
    if (stored == raw) {
      memcpy(rows, data, raw);
    } else {
      REQUIRE(compression && inflate_zlib(data, stored, packed, raw), "corrupt zip chunk");
      /* OpenEXR's zip codec: delta-coded bytes, then the two halves interleaved. */
      for (size_t i = 1; i < raw; i++) packed[i] = (uint8_t)(packed[i - 1] + packed[i] - 128);
      for (size_t i = 0; i < raw; i++) rows[i] = packed[(i & 1 ? (raw + 1) / 2 : 0) + i / 2];
    }
    for (size_t pixel = 0; pixel < raw / 16; pixel++) {
      const uint8_t *line = rows + pixel / SIZE * row + pixel % SIZE * 4;
      float abgr[4];
      for (int c = 0; c < 4; c++) {
        uint32_t word = u32(line + (size_t)c * SIZE * 4);
        memcpy(&abgr[c], &word, 4);
        REQUIRE(isfinite(abgr[c]) && abgr[c] >= 0, "non-finite or negative sample");
      }
      float light = abgr[1] + abgr[2] + abgr[3];
      REQUIRE(abgr[0] > 0, "uncovered pixel");
      lit += light > 0;
      low = light < low ? light : low;
      high = light > high ? light : high;
    }
  }
  REQUIRE(pos == size, "trailing data");
  REQUIRE(lit == SIZE * SIZE && high > low, "empty or flat image");
  printf("sdk.exr: %dx%d, %d samples, light %g to %g\n", SIZE, SIZE, SAMPLES, low / 3, high / 3);
  return 0;
}

int main(int argc, char **argv) {
  BaScene scene;
  uint32_t id;
  const float vertices[] = {-1, -1, 0, 1, -1, 0, 0, 1, 0};
  const uint32_t faces[] = {0, 1, 2};
  CHECK(ba_scene_new(&scene));
  CHECK(ba_scene_add_mesh(scene, "Triangle", vertices, 3, faces, 1, &id));
  CHECK(ba_scene_save_blend(scene, "sdk.blend"));
  CHECK(ba_scene_free(scene));
  CHECK(ba_scene_open_blend("sdk.blend", &scene));
  if (argc > 1 && !strcmp(argv[1], "render")) {
    const BaRenderOptions options = {0};
    CHECK(ba_scene_export_bsg1(scene, "sdk.bsg", "sdk.bin", SIZE, SIZE, SAMPLES));
    CHECK(ba_render_bsg1_with_options(NULL, "sdk.bsg", "sdk.bin", "sdk.exr", "CPU", NULL, &options));
    if (check_exr("sdk.exr")) return 1;
  }
  CHECK(ba_scene_free(scene));
  puts("baku SDK smoke passed");
  return 0;
}