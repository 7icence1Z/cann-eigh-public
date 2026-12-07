// ============================================================================
// hostprobe.cpp -- [w571y ublayout] UB-occupancy probe driver (host_main variant)
//
// 与 ref/tools/hostsim_kmax2/host_main.cpp 的差别（只加探针，不改数值）：
//   1) 四把锁，防「包装文件改名 -> 静默回落到 SHIM 目录另一个包装文件」的假绿：
//      L1 包装文件必须叫 _kernel_under_test.cpp 且落在包含者（本 build 目录）里
//      L2 包装文件里的 HS_KERNEL_PATH / HS_EXPECT_MD5 与 argv、磁盘实测 md5 三方互校
//      L3 本目录 poison/_kernel_under_test.cpp 是 #error，-I 链排在 SHIM 之前
//      L4 编译期 static_assert 指纹（kSmallUb / kInvitMaxClus），运行期再核 M1DSmPad 等
//   2) 一次 launch 前后打印整片 UB 的记账：每块缓冲的 GetPhyAddr / GetSize / 声明字节 /
//      虚拟 UB 偏移 / 金丝雀扫描得到的「实际被写过的最远地址」
//   3) mode 9 = 从 EIGH_MATRIX_FILE 读矩阵（与 host_main 一致）
//
// usage: hostprobe <n> <batch> <uplo> [mode] [seed] [out] [blocks] [expPath] [expMd5]
// ============================================================================
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>

#include "kernel_operator.h"        // 本目录的补丁副本（原 shim + UB 记账/越界哨）
#include "_kernel_under_test.cpp"   // 由 ubprobe.py 生成：HS_KERNEL_PATH / HS_EXPECT_MD5

#ifndef HS_KERNEL_PATH
#error "POISON: HS_KERNEL_PATH undefined -- wrapper not included (fell through to poison dir)"
#endif
#ifndef HS_EXPECT_MD5
#error "POISON: HS_EXPECT_MD5 undefined"
#endif
// L4（编译期）：这两个开关一变，n<=64 的整形路径就换了，指纹必须跟着换。
#if defined(HS_CFG_SWITCH_TEST)
// 锁 4（开关配置版）：故意改 kSmallUb/kSmallALine 做对照实验时，断言**期望值**
//   而不是 true —— 仍然能拦住"编错文件"，因为期望值是本次实验显式声明的。
static_assert(kSmallUb == (HS_CFG_SWITCH_TEST), "L4 fail: kSmallUb != expected(config)");
#else
static_assert(kSmallUb == true, "L4 fail: kSmallUb != true");
#endif
static_assert(kInvitMaxClus == 3, "L4 fail: kInvitMaxClus != 3");

// ---------------------------------------------------------------------- md5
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
    if (!f) return std::string("<cannot-open>");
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
    // MUST keep appending into m.buf: it still holds the m.n trailing file bytes.
    // (A fresh zeroed block here silently loses them -- that bug cost one round.)
    while (i < pn) {
        const size_t take = std::min((size_t)64 - m.n, pn - i);
        std::memcpy(m.buf + m.n, pad + i, take);
        m.n += take; i += take;
        if (m.n == 64) { block(m, m.buf); m.n = 0; }
    }
    char out[33];
    const uint32_t v[4] = { m.a, m.b, m.c, m.d };
    for (int k = 0; k < 4; ++k)
        for (int j = 0; j < 4; ++j)
            std::sprintf(out + k*8 + j*2, "%02x", (unsigned)((v[k] >> (8*j)) & 0xff));
    out[32] = 0;
    return std::string(out);
}
}  // namespace hs_md5

// ------------------------------------------------------------------- xorshift
struct Xs32 {
    uint32_t s;
    explicit Xs32(uint32_t seed) : s(seed ? seed : 0x9E3779B9u) {}
    uint32_t next() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
    float uni() { return (float)((next() >> 8) & 0xFFFFFF) / (float)0x1000000 * 2.0f - 1.0f; }
};

static void BuildSym(float* A, int64_t n, int64_t batch, int mode, uint32_t seed) {
    Xs32 rng(seed);
    for (int64_t b = 0; b < batch; ++b) {
        float* Ab = A + b * n * n;
        if (mode == 1) {
            // 强聚集谱：Q diag(d) Q^T，d = i/4（大量重根，压 deflation）
            std::vector<double> M((size_t)(n * n));
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j < n; ++j) M[(size_t)(i * n + j)] = rng.uni();
            for (int64_t j = 0; j < n; ++j) {
                for (int64_t k = 0; k < j; ++k) {
                    double d = 0.0;
                    for (int64_t i = 0; i < n; ++i) d += M[(size_t)(i*n+j)] * M[(size_t)(i*n+k)];
                    for (int64_t i = 0; i < n; ++i) M[(size_t)(i*n+j)] -= d * M[(size_t)(i*n+k)];
                }
                double nn = 0.0;
                for (int64_t i = 0; i < n; ++i) nn += M[(size_t)(i*n+j)] * M[(size_t)(i*n+j)];
                nn = std::sqrt(nn) + 1e-20;
                for (int64_t i = 0; i < n; ++i) M[(size_t)(i*n+j)] /= nn;
            }
            std::vector<double> D((size_t)n);
            for (int64_t i = 0; i < n; ++i) D[(size_t)i] = (double)(i / 4);
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j < n; ++j) {
                    double acc = 0.0;
                    for (int64_t k = 0; k < n; ++k)
                        acc += M[(size_t)(i*n+k)] * D[(size_t)k] * M[(size_t)(j*n+k)];
                    Ab[i * n + j] = (float)acc;
                }
        } else if (mode == 2) {
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = i; j < n; ++j) {
                    float v = rng.uni() * (1.0f + (float)i * 0.5f);
                    Ab[i * n + j] = v; Ab[j * n + i] = v;
                }
        } else {
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = i; j < n; ++j) {
                    float v = rng.uni();
                    Ab[i * n + j] = v; Ab[j * n + i] = v;
                }
        }
    }
}

// ------------------------------------------------------------- UB 记账打印
static void DumpUbTable(int64_t n) {
    auto& L = AscendC::HsUbMetaList();
    const bool canary = AscendC::HsUbCanaryOn();
    const uint32_t cbits = AscendC::HS_UB_CANARY_BITS;
    int64_t sumDecl = 0, sum32 = 0, maxEndDecl = 0, maxEndWritten = 0;
    std::fprintf(stderr, "[UBPROBE] n=%lld buffers=%d canary=%d  (declared/registered/written are BYTES)\n",
                 (long long)n, (int)L.size(), (int)canary);
    std::fprintf(stderr, "[UBPROBE] %-5s %-11s %-11s %-7s %-6s %-11s %-11s %-11s\n",
                 "ord", "virt32_off", "base", "elems", "esize", "declared", "registered", "written");
    for (size_t i = 0; i < L.size(); ++i) {
        const AscendC::HsUbMeta& m = L[i];
        int64_t written = -1;
        if (canary) {
            // 从末往头扫：找最后一个「位模式 != 金丝雀」的 float ⇒ 实际被写过的最远字节
            const int64_t nw = m.registered / 4;          // registered 是 32B 的倍数 ⇒ 4 的倍数
            const float* base = (const float*)m.base;
            int64_t last = -1;
            for (int64_t k = nw - 1; k >= 0; --k) {
                uint32_t b;
                std::memcpy(&b, &base[k], 4);
                if (b != cbits) { last = k; break; }
            }
            written = (last < 0) ? 0 : (last + 1) * 4;
            // 再扫 slack（超出 registered 的那段）：真溢出会落到这里
            const int64_t ns = m.slack / 4;
            if (ns > 0) {
                for (int64_t k = ns - 1; k >= 0; --k) {
                    uint32_t b;
                    std::memcpy(&b, &((const float*)m.base)[nw + k], 4);
                    if (b != cbits) { written = (nw + k + 1) * 4; break; }
                }
            }
        }
        // 尾部 16 个 float 的位模式（只在 HS_UB_DUMP 时打印），用于识别"谁越过末尾写了什么"
        if (canary && getenv("HS_UB_DUMP") != nullptr) {
            const float* b2 = (const float*)m.base;
            std::fprintf(stderr, "[UBPROBE][tail] ord=%d slack=%lld off_bytes=%lld : ", m.order,
                         (long long)m.slack, (long long)m.virt32);
            for (int64_t k = m.registered/4 - 4; k < m.registered/4 + m.slack/4; ++k) {
                uint32_t bb; std::memcpy(&bb, &b2[k], 4);
                std::fprintf(stderr, "%lld:%08x(%g) ", (long long)k, bb, (double)b2[k]);
            }
            // 末尾连续 0 的起点 + 全缓冲最后一个非 0 元素
            {
                const int64_t tot = (m.registered + m.slack) / 4;
                int64_t lastNz = -1;
                for (int64_t k = tot - 1; k >= 0; --k)
                    if (b2[k] != 0.0f) { lastNz = k; break; }
                int64_t zStart = tot;
                for (int64_t k = tot - 1; k >= 0; --k) {
                    if (b2[k] != 0.0f) break;
                    zStart = k;
                }
                std::fprintf(stderr, "[UBPROBE][zeros] ord=%d lastNonZeroIdx=%lld zeroRunStart=%lld"
                                     " zeroRunLen=%lld\n",
                             m.order, (long long)lastNz, (long long)zStart, (long long)(tot - zStart));
            }
            std::fprintf(stderr, "\n");
        }
        const int64_t endWritten = (written < 0) ? (m.virt32 + m.declared) : (m.virt32 + written);
        sumDecl += m.declared; sum32 += ((m.declared + 31) / 32) * 32;
        maxEndDecl = std::max(maxEndDecl, m.virt32 + m.declared);
        if (written >= 0) maxEndWritten = std::max(maxEndWritten, endWritten);
        std::fprintf(stderr, "[UBPROBE] %-5d %-11lld %-11p %-7lld %-6lld %-11lld %-11lld %-11lld\n",
                     m.order, (long long)m.virt32, m.base, (long long)m.elems, (long long)m.esize,
                     (long long)m.declared, (long long)m.registered, (long long)written);
    }
    std::fprintf(stderr, "[UBPROBE] SUM declared=%lld B sum_roundup32=%lld B maxVirtEnd(declared)=%lld B"
                         " maxVirtEnd(written)=%lld B\n",
                 (long long)sumDecl, (long long)sum32, (long long)maxEndDecl, (long long)maxEndWritten);
    std::fprintf(stderr, "[UBPROBE] LIMIT ub_size=%lld ub_usable=%lld left_declared=%lld left_written=%lld\n",
                 (long long)EIGH_UB_SIZE, (long long)EIGH_UB_USABLE,
                 (long long)(EIGH_UB_SIZE - maxEndDecl),
                 (long long)(EIGH_UB_SIZE - (canary ? maxEndWritten : maxEndDecl)));
    // ⚠ HsCntTotal(phase, field) 只读**一个 phase**；全部 phase 之和必须自己加。
    auto sumField = [](int f) {
        long long v = 0;
        for (int k = 0; k < 128; ++k) v += ::HsCntTotal(k, f);
        return v;
    };
    std::fprintf(stderr, "[UBPROBE] SUM counters vops=%lld velems=%lld ubGet=%lld ubSet=%lld gmGet=%lld gmSet=%lld"
                         " len<=4=%lld <=16=%lld <=64=%lld <=256=%lld >256=%lld\n",
                 sumField(5), sumField(4), sumField(0), sumField(1), sumField(2), sumField(3),
                 sumField(6), sumField(7), sumField(8), sumField(9), sumField(10));
    std::fprintf(stderr, "[UBPROBE] PROBE");
    for (int k = 0; k < 16; ++k) std::fprintf(stderr, " p%d=%lld", k, AscendC::HsProbeGet(k));
    std::fprintf(stderr, "\n");
    if (!AscendC::HsFnTable().empty()) {
        std::fprintf(stderr, "[UBPROBE] FNS fired=%d\n", (int)AscendC::HsFnTable().size());
        for (size_t i = 0; i < AscendC::HsFnTable().size(); ++i)
            std::fprintf(stderr, "[UBPROBE] FN %s %lld\n", AscendC::HsFnTable()[i].name,
                         AscendC::HsFnTable()[i].cnt);
    }
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: hostprobe <n> <batch> <uplo> [mode] [seed] [out] [blocks]"
                             " [expPath] [expMd5]\n");
        return 2;
    }
    const int64_t n      = std::atoll(argv[1]);
    const int64_t batch  = std::atoll(argv[2]);
    const int     uplo   = std::atoi(argv[3]);
    const int     mode   = (argc > 4) ? std::atoi(argv[4]) : 0;
    const uint32_t seed  = (argc > 5) ? (uint32_t)std::strtoul(argv[5], nullptr, 10) : 12345u;
    const char*   out    = (argc > 6) ? argv[6] : "hostprobe_out.bin";
    const int64_t blocks = (argc > 7) ? std::atoll(argv[7]) : 1;
    const char*   expPath = (argc > 8) ? argv[8] : nullptr;
    const char*   expMd5  = (argc > 9) ? argv[9] : nullptr;

    // ---------------- lock 2: path / md5 from three independent sources ------
    const std::string gotMd5 = hs_md5::file_md5(HS_KERNEL_PATH);
    std::fprintf(stderr, "[HS] L2 kernel=%s\n[HS] L2 md5=%s expect=%s\n",
                 HS_KERNEL_PATH, gotMd5.c_str(), HS_EXPECT_MD5);
    if (gotMd5 != std::string(HS_EXPECT_MD5)) {
        std::fprintf(stderr, "[HS][FATAL] kernel md5 != compile-time claim -> not the expected file\n");
        return 9;
    }
    if (expPath != nullptr && std::string(expPath) != std::string(HS_KERNEL_PATH)) {
        std::fprintf(stderr, "[HS][FATAL] argv path %s != compiled %s\n", expPath, HS_KERNEL_PATH);
        return 9;
    }
    if (expMd5 != nullptr && std::string(expMd5) != gotMd5) {
        std::fprintf(stderr, "[HS][FATAL] argv md5 %s != measured %s\n", expMd5, gotMd5.c_str());
        return 9;
    }
    std::fprintf(stderr, "[HS] L4 kSmallUb=%d kInvitMaxClus=%lld\n",
                 (int)kSmallUb, (long long)kInvitMaxClus);
    if (M1DSmPad(15) != 16) {
        std::fprintf(stderr, "[HS][FATAL] L4 runtime fingerprint mismatch: M1DSmPad(15)=%lld\n",
                     (long long)M1DSmPad(15));
        return 9;
    }

    const size_t nA = (size_t)(n * n * batch);
    std::vector<float> A(nA), W((size_t)(n * batch)), V(nA);
    if (mode == 9) {
        const char* mf = std::getenv("EIGH_MATRIX_FILE");
        if (mf == nullptr) { std::fprintf(stderr, "[HS] mode=9 needs EIGH_MATRIX_FILE\n"); return 2; }
        FILE* fp = std::fopen(mf, "rb");
        if (fp == nullptr) { std::fprintf(stderr, "[HS] cannot open %s\n", mf); return 2; }
        const size_t got = std::fread(A.data(), sizeof(float), nA, fp);
        std::fclose(fp);
        if (got != nA) { std::fprintf(stderr, "[HS] matrix too short %zu/%zu\n", got, nA); return 2; }
    } else {
        BuildSym(A.data(), n, batch, mode, seed);
    }

#ifdef EighGmSliceFloats
    const size_t wsPerBatch = (size_t)EighGmSliceFloats(n);
#else
    const size_t wsPerBatch = (size_t)(2LL * (6LL * n * n + 12LL * n + 128LL) + n * n + 127LL);
#endif
    const size_t kSysWsFloats = (size_t)(EIGH_SYS_WORKSPACE_BYTES / 4);
    const size_t wsFloats = kSysWsFloats + wsPerBatch * (size_t)batch + 4096;
    std::vector<float> ws(wsFloats, 0.0f);

    LinalgEighTilingData td{};
    td.length    = (uint32_t)(n * n * batch);
    td.batch     = (uint32_t)batch;
    td.n         = (uint32_t)n;
    td.uplo      = (uint32_t)uplo;
    td.strideN   = (uint32_t)n;
    td.numBlocks = (uint32_t)blocks;
    td.maxSweeps = 100;
    td.tol       = 0.0f;
    td.reorthEps = 0.0f;
    td.reserve0  = 0.0f;

    AscendC::McSetBlocks(blocks);
    AscendC::McSetThreadCtx(0, blocks);

    AscendC::UbReset();
    AscendC::HsUbRegions().clear();
    AscendC::HsUbMetaList().clear();
    AscendC::HsUbVirtRaw() = 0;
    AscendC::HsUbVirt32() = 0;
    std::memset(HsCtx().cnt, 0, sizeof(long long) * 128 * 11);

    linalg_eigh<float>((GM_ADDR)A.data(), (GM_ADDR)W.data(), (GM_ADDR)V.data(),
                       (GM_ADDR)ws.data(), (GM_ADDR)&td);

    DumpUbTable(n);

    FILE* f = std::fopen(out, "wb");
    if (!f) { std::perror("fopen"); return 3; }
    int32_t hdr[2] = { (int32_t)n, (int32_t)batch };
    std::fwrite(hdr, sizeof(int32_t), 2, f);
    std::fwrite(A.data(), sizeof(float), nA, f);
    std::fwrite(W.data(), sizeof(float), (size_t)(n * batch), f);
    std::fwrite(V.data(), sizeof(float), nA, f);
    std::fclose(f);
    return 0;
}
