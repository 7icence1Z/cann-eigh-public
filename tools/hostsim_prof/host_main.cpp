// ============================================================================
// 主机侧驱动（W29-HOSTSIM）
//
// 把某个变体的 linalg_eigh.cpp **原样** include 进来，在 PC 上跑完整算法：
//   1. 造一个对称矩阵 A（可选几种难度分布）
//   2. malloc A / W / V / workspace
//   3. 填 LinalgEighTilingData，调一次 linalg_eigh<float>(...)
//   4. 把 A / W / V 落盘，交给 run.py 与 scipy.linalg.eigh 对拍
//
// 编译：g++ -O2 -std=c++17 -I<shim> -I<variant> -DKERNEL_PATH="<variant>/linalg_eigh.cpp"
// ============================================================================
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <cmath>
#include <chrono>   // [w95] 净计时
#include <limits>   // [w97] workspace 投毒

#include "kernel_operator.h"        // 主机侧 AscendC 替身
#include "_kernel_under_test.cpp"   // 由 run.py 生成：only `#include "<变体>/linalg_eigh.cpp"`


// ------------------------------------------------------------------ 随机数
struct Xs32 {
    uint32_t s;
    explicit Xs32(uint32_t seed) : s(seed ? seed : 0x9E3779B9u) {}
    uint32_t next() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
    float uni() { return (float)((next() >> 8) & 0xFFFFFF) / (float)0x1000000 * 2.0f - 1.0f; }
};

// ------------------------------------------------------------------ 造矩阵
// mode 0: 一般随机对称
// mode 1: 强聚集谱（模拟 deflation 压力）
// mode 2: 病态（10^6 条件数）
static void BuildSym(float* A, int64_t n, int64_t batch, int mode, uint32_t seed) {
    Xs32 rng(seed);
    std::vector<float> M((size_t)(n * n));
    for (int64_t b = 0; b < batch; ++b) {
        float* Ab = A + b * n * n;
        if (mode == 0) {
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = i; j < n; ++j) {
                    float v = rng.uni();
                    Ab[i * n + j] = v;
                    Ab[j * n + i] = v;
                }
        } else if (mode == 1) {
            // A = Q D Q^T，D 里大量重复/近重复特征值
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j < n; ++j) M[(size_t)(i * n + j)] = rng.uni();
            // 简易正交化（Gram-Schmidt）
            for (int64_t j = 0; j < n; ++j) {
                for (int64_t k = 0; k < j; ++k) {
                    float d = 0.0f;
                    for (int64_t i = 0; i < n; ++i) d += M[(size_t)(i * n + j)] * M[(size_t)(i * n + k)];
                    for (int64_t i = 0; i < n; ++i) M[(size_t)(i * n + j)] -= d * M[(size_t)(i * n + k)];
                }
                float nn = 0.0f;
                for (int64_t i = 0; i < n; ++i) nn += M[(size_t)(i * n + j)] * M[(size_t)(i * n + j)];
                nn = std::sqrt(nn) + 1e-20f;
                for (int64_t i = 0; i < n; ++i) M[(size_t)(i * n + j)] /= nn;
            }
            std::vector<float> D((size_t)n);
            for (int64_t i = 0; i < n; ++i) D[(size_t)i] = (float)(i / 4);  // 每 4 个聚成一簇
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j < n; ++j) {
                    double acc = 0.0;
                    for (int64_t k = 0; k < n; ++k)
                        acc += (double)M[(size_t)(i * n + k)] * (double)D[(size_t)k] * (double)M[(size_t)(j * n + k)];
                    Ab[i * n + j] = (float)acc;
                }
        } else {
            float scale = 1e-6f;
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = i; j < n; ++j) {
                    float v = rng.uni() * (1.0f + (float)i * scale * 1e6f / (float)n);
                    Ab[i * n + j] = v;
                    Ab[j * n + i] = v;
                }
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr,
            "用法: host_main <n> <batch> <uplo> [mode] [seed] [out.bin]\n");
        return 2;
    }
    const int64_t n     = std::atoll(argv[1]);
    const int64_t batch = std::atoll(argv[2]);
    const int     uplo  = std::atoi(argv[3]);
    const int     mode  = (argc > 4) ? std::atoi(argv[4]) : 0;
    const uint32_t seed = (argc > 5) ? (uint32_t)std::strtoul(argv[5], nullptr, 10) : 12345u;
    const char* out     = (argc > 6) ? argv[6] : "hostsim_out.bin";
    const int64_t blocks = (argc > 7) ? std::atoll(argv[7]) : 1;   // [w51-par] 多核模拟

    const size_t nA = (size_t)(n * n * batch);
    std::vector<float> A(nA), W((size_t)(n * batch)), V(nA);
    // [W60] mode 9：从 EIGH_MATRIX_FILE 读取外部矩阵（n*batch*n 个 float32，行主序）
    //   用途：复现平台某个 case 的数据家族（简并谱/块对角/秩亏…），
    //   本地比对 golden 时才能针对性地造出"我们与参考基不同"的用例。
    if (mode == 9) {
        const char* mf = std::getenv("EIGH_MATRIX_FILE");
        if (mf == nullptr) {
            std::fprintf(stderr, "[HOSTSIM] mode=9 需要 EIGH_MATRIX_FILE\n");
            return 2;
        }
        FILE* fp = std::fopen(mf, "rb");
        if (fp == nullptr) { std::fprintf(stderr, "[HOSTSIM] 打不开 %s\n", mf); return 2; }
        const size_t got = std::fread(A.data(), sizeof(float), nA, fp);
        std::fclose(fp);
        if (got != nA) {
            std::fprintf(stderr, "[HOSTSIM] 矩阵元素数不足：读到 %zu，需要 %zu\n", got, nA);
            return 2;
        }
    } else {
        BuildSym(A.data(), n, batch, mode, seed);
    }
    std::fill(W.begin(), W.end(), 0.0f);
    std::fill(V.begin(), V.end(), 0.0f);

    // workspace：每 batch 一片，片内要放 2*EighGmTfSlots + n^2 个 float
    // 新版 tiling 头提供了 EighGmSliceFloats；老基线（提交骨架）没有该宏，按同式手算
#ifdef EighGmSliceFloats
    const size_t wsPerBatch = (size_t)EighGmSliceFloats(n);
#else
    const size_t wsPerBatch = (size_t)(2LL * (6LL * n * n + 12LL * n + 128LL) + n * n + 127LL);
#endif
    // workspace 布局与真机一致：起始 16MB 系统保留区 + 之后才是用户区。
    // kernel 必须用 AscendC::GetUserWorkspace() 才能拿到用户区起点；
    // 谁要是往基址写，在本机也不会被"沉默通过"（写进保留区，内容会被下面的用户区覆盖）。
    const size_t kSysWsFloats = (size_t)(EIGH_SYS_WORKSPACE_BYTES / 4);
    const size_t wsFloats = kSysWsFloats + wsPerBatch * (size_t)batch + 4096;
    std::vector<float> ws(wsFloats, 0.0f);
    // [w97] workspace 投毒：真机上 workspace 是「复用/未清零」的内存，本地却恒为零 ⇒
    //   kernel 若读了没写过的槽，本地永远看不出来，真机则逐次不同（甚至跑飞 ⇒ RE）。
    //   EIGH_WS_POISON=nan|big|rand 三种毒化 + 随机初始填充（在 kernel 之前）。
    {
        const char* pm = std::getenv("EIGH_WS_POISON");
        if (pm != nullptr) {
            std::uint32_t st = 12345u;
            // EIGH_WS_POISON_SEG="lo:hi"：只毒化每个 slice 内的 float 区间 [lo,hi)（定位用）
            int64_t segLo = 0, segHi = (int64_t)wsPerBatch;
            const char* sg = std::getenv("EIGH_WS_POISON_SEG");
            if (sg != nullptr) {
                long long a = 0, b2 = 0;
                if (std::sscanf(sg, "%lld:%lld", &a, &b2) == 2) {
                    segLo = (int64_t)a;
                    segHi = (int64_t)b2;
                }
            }
            for (size_t i = 0; i < wsFloats; ++i) {
                const int64_t rel = (int64_t)i - (int64_t)kSysWsFloats;
                if (rel < 0) continue;
                const int64_t inSlice = rel % (int64_t)wsPerBatch;
                if (inSlice < segLo || inSlice >= segHi) continue;
                if (std::strcmp(pm, "nan") == 0) {
                    ws[i] = std::numeric_limits<float>::quiet_NaN();
                } else if (std::strcmp(pm, "big") == 0) {
                    ws[i] = 1.0e30f;
                } else if (std::strcmp(pm, "rand") == 0) {
                    st = st * 1664525u + 1013904223u;           // 简单 LCG
                    ws[i] = ((float)(st >> 8) / 16777216.0f) * 2.0f - 1.0f;
                }
            }
            std::fprintf(stderr, "[HOSTSIM] workspace 毒化 = %s seg=[%lld,%lld)\n",
                         pm, (long long)segLo, (long long)segHi);
        }
    }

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

    AscendC::UbReset();
    std::fprintf(stderr, "[HOSTSIM] n=%lld batch=%lld uplo=%d mode=%d seed=%u ws=%zu floats blocks=%lld\n",
                 (long long)n, (long long)batch, uplo, mode, seed, wsFloats, (long long)blocks);

    // [w51-par] blocks>1：用多个 std::thread 模拟多个 AIV 核，共享同一块 GM
    //   （UB 是 Process 内的局部对象，天然按线程隔离；SyncAll 走真屏障）。
    // [w95] 净计时：只掐 kernel 调用本身（排除进程启动 / 16MB workspace 清零 / 文件 IO），
    //   这样才能用平台已知的 per-case 用时反推设备倍率。
    const auto t_kstart = std::chrono::steady_clock::now();
    AscendC::McSetBlocks(blocks);
    if (blocks <= 1) {
        AscendC::McSetThreadCtx(0, 1);
        linalg_eigh<float>((GM_ADDR)A.data(), (GM_ADDR)W.data(), (GM_ADDR)V.data(),
                           (GM_ADDR)ws.data(), (GM_ADDR)&td);
    } else {
        std::vector<std::thread> th;
        th.reserve((size_t)blocks);
        for (int64_t i = 0; i < blocks; ++i) {
            th.emplace_back([&, i]() {
                AscendC::McSetThreadCtx(i, blocks);
                linalg_eigh<float>((GM_ADDR)A.data(), (GM_ADDR)W.data(), (GM_ADDR)V.data(),
                                   (GM_ADDR)ws.data(), (GM_ADDR)&td);
                // 死锁前提自检：所有核执行的屏障次数必须相同
                if (std::getenv("EIGH_MC_VERBOSE") != nullptr) {
                    std::fprintf(stderr, "[mc] blk=%lld syncs=%lld ub=%lld\n",
                                 (long long)i, (long long)AscendC::SyncAllCount(),
                                 (long long)AscendC::UbAllocBytes());
                }
            });
        }
        for (auto& t : th) t.join();
    }

    const double kms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t_kstart).count();
    std::fprintf(stderr, "[HOSTSIM] kernel_ms=%.3f\n", kms);
    std::fprintf(stderr, "[HOSTSIM] UB 累计占用 = %lld B / %lld B\n",
                 (long long)AscendC::UbAllocBytes(), (long long)AscendC::UbLimitBytes());

    FILE* f = std::fopen(out, "wb");
    if (!f) { std::perror("fopen"); return 3; }
    int32_t hdr[2] = { (int32_t)n, (int32_t)batch };
    std::fwrite(hdr, sizeof(int32_t), 2, f);
    std::fwrite(A.data(), sizeof(float), nA, f);
    std::fwrite(W.data(), sizeof(float), (size_t)(n * batch), f);
    std::fwrite(V.data(), sizeof(float), nA, f);
    std::fclose(f);
    std::fprintf(stderr, "[HOSTSIM] 已写入 %s\n", out);
    return 0;
}

