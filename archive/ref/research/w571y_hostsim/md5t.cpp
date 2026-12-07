#include <cstdio>
#include <cstring>
#include <cstdint>
#include <string>
#include <algorithm>
namespace hs_md5 {
struct Ctx { uint32_t a, b, c, d; uint64_t len; unsigned char buf[64]; size_t n; };
static inline uint32_t rol(uint32_t x, int c) { return (x << c) | (x >> (32 - c)); }
static const uint32_t K[64] = {
    0xd76aa478u,0xe8c7b756u,0x242070dbu,0xc1bdceeeu,0xf57c0fafu,0x4787c62au,0xa8304613u,0xfd469501u,
    0x698098d8u,0x8b44f7afu,0xffff5bb1u,0x895cd7beu,0x6b901122u,0xfd987193u,0xa679438eu,0x49b40821u,
    0xf61e2562u,0xc040b340u,0x265e5a51u,0xe9b6c7aau,0xd62f105du,0x02441453u,0xd8a1e681u,0xe7d3fbc8u,
    0x21e1cde6u,0xc33707d6u,0xf4d50d87u,0x455a14edu,0xa9e3e905u,0xfcefa3f8u,0x676f02d9u,0x8d2a4c8au,
    0xfffa3942u,0x8771f681u,0x6d9d6122u,0xfde5380cu,0xa4beea44u,0x4bdecfa9u,0xf6bb4b60u,0xbebfbc70u,
    0x289b7ec6u,0xeaa127fau,0xd4ef3085u,0x04881d05u,0xd9d4d039u,0xe6db99e5u,0x1fa27cf8u,0xc4ac5665u,
    0xf4292244u,0x432aff97u,0xab9423a7u,0xfc93a039u,0x655b59c3u,0x8f0ccc92u,0xffeff47du,0x85845dd1u,
    0x6fa87e4fu,0xfe2ce6e0u,0xa3014314u,0x4e0811a1u,0xf7537e82u,0xbd3af235u,0x2ad7d2bbu,0xeb86d391u };
static const int S[64] = { 7,12,17,22,7,12,17,22,7,12,17,22,7,12,17,22,
                           5, 9,14,20,5, 9,14,20,5, 9,14,20,5, 9,14,20,
                           4,11,16,23,4,11,16,23,4,11,16,23,4,11,16,23,
                           6,10,15,21,6,10,15,21,6,10,15,21,6,10,15,21 };
static void block(Ctx& m, const unsigned char* p) {
    uint32_t w[16];
    for (int i = 0; i < 16; ++i)
        w[i] = (uint32_t)p[i*4] | ((uint32_t)p[i*4+1] << 8) |
               ((uint32_t)p[i*4+2] << 16) | ((uint32_t)p[i*4+3] << 24);
    uint32_t A = m.a, B = m.b, C = m.c, D = m.d;
    for (int i = 0; i < 64; ++i) {
        uint32_t f; int g;
        if (i < 16)      { f = (B & C) | (~B & D);  g = i; }
        else if (i < 32) { f = (D & B) | (~D & C);  g = (5*i + 1) & 15; }
        else if (i < 48) { f = B ^ C ^ D;           g = (3*i + 5) & 15; }
        else             { f = C ^ (B | ~D);        g = (7*i) & 15; }
        const uint32_t tmp = D;
        D = C; C = B;
        B = B + rol(A + f + K[i] + w[g], S[i]);
        A = tmp;
    }
    m.a += A; m.b += B; m.c += C; m.d += D;
}
static std::string file_md5(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return std::string("<打不开>");
    Ctx m{0x67452301u,0xefcdab89u,0x98badcfeu,0x10325476u,0,{0},0};
    unsigned char buf[65536]; size_t r;
    while ((r = std::fread(buf, 1, sizeof(buf), f)) > 0) {
        m.len += r;
        size_t i = 0;
        while (i < r) {
            const size_t take = std::min((size_t)64 - m.n, r - i);
            std::memcpy(m.buf + m.n, buf + i, take);
            m.n += take; i += take;
            if (m.n == 64) { block(m, m.buf); m.n = 0; }
        }
    }
    std::fclose(f);
    const uint64_t bits = m.len * 8;
    unsigned char pad[72]; size_t pn = 0;
    pad[pn++] = 0x80;
    while (((m.len + pn) % 64) != 56) pad[pn++] = 0;
    for (int i = 0; i < 8; ++i) pad[pn++] = (unsigned char)((bits >> (8*i)) & 0xff);
    size_t i = 0;
    // ★ 必须续写到 m.buf（里面还压着文件末尾 m.n 个字节），不能另开一个 fresh 块
    while (i < pn) {
        const size_t take = std::min((size_t)64 - m.n, pn - i);
        std::memcpy(m.buf + m.n, pad + i, take);
        m.n += take; i += take;
        if (m.n == 64) { block(m, m.buf); m.n = 0; }
    }
    std::fprintf(stderr,"[DBG] final len=%llu n=%zu a=%08x b=%08x c=%08x d=%08x\n",(unsigned long long)m.len,m.n,m.a,m.b,m.c,m.d);
    char out[33];
    const uint32_t v[4] = { m.a, m.b, m.c, m.d };
    for (int k = 0; k < 4; ++k)
        for (int j = 0; j < 4; ++j)
            std::sprintf(out + k*8 + j*2, "%02x", (unsigned)((v[k] >> (8*j)) & 0xff));
    out[32] = 0;
    return std::string(out);
}
}

int main(int argc, char** argv){
  for (int i=1;i<argc;++i) printf("%s  %s\n", hs_md5::file_md5(argv[i]).c_str(), argv[i]);
  return 0;
}
