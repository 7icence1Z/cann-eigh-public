/**
 * main.cpp —— 探针的 host 驱动（纯 ACL 运行时，不需要 tiling、不需要 aclnn）
 *
 * 一次进程内做三件事：
 *   1) 先把 PROBE_WARM 次「热身 launch」打出去（默认 40 次：项目实测首 5 次频率
 *      只有 14.0~14.9，第 26 次起才稳定在 4.3~4.5 那档，官方默认 --warm-up=5 不够）
 *   2) 再打 PROBE_GROUPS 轮，每轮按 PROBE_KLIST 的顺序把各个 K 臂各打一次
 *      —— 「同一个进程、相邻时刻」交错采样，是差分估计最有效的降噪手段
 *   3) 全部同步完成后把 out 拷回主机，校验回读（防 DCE 的端到端证据）
 *
 * 全部配置走环境变量，因此一个二进制覆盖整张扫参表：
 *   PROBE_N PROBE_M PROBE_REP PROBE_VARIANT PROBE_SEM PROBE_BLOCKDIM
 *   PROBE_KLIST（例如 "0,1,2,3"） PROBE_WARM PROBE_GROUPS PROBE_TAG PROBE_VERBOSE
 *
 * 线上纪律：kernel 侧一律不打印；host 侧默认静默（PROBE_VERBOSE=1 才写 stderr），
 * 避免 stdout 被 msopprof 的 --application= 尾巴参数解析吃掉。
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>

#include "acl/acl.h"

// ascendc_library() 自动生成的入口（见 ascendc.cmake）
extern void probe_sync_do(uint32_t blockDim, void *stream,
                          uint8_t *inGm, uint8_t *outGm, uint8_t *cfgGm);

namespace {

constexpr int32_t kTileElems  = 512;
constexpr int32_t kNumBuf     = 8;
constexpr int32_t kTotalElems = kTileElems * kNumBuf;   // 4096
constexpr int32_t kTailElems  = 8;
constexpr int32_t kCfgLen     = 16;
constexpr int32_t kMaxArms    = 8;

int32_t EnvInt(const char *name, int32_t def)
{
    const char *s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') {
        return def;
    }
    return static_cast<int32_t>(std::strtol(s, nullptr, 10));
}

int32_t g_verbose = 0;

#define ACL_OK(expr)                                                                  \
    do {                                                                              \
        aclError _e = (expr);                                                         \
        if (_e != ACL_SUCCESS) {                                                      \
            std::fprintf(stderr, "[probe] acl error %d at %s:%d\n",                   \
                         static_cast<int>(_e), __FILE__, __LINE__);                   \
            return 2;                                                                 \
        }                                                                             \
    } while (0)

}  // namespace

int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;

    g_verbose = EnvInt("PROBE_VERBOSE", 0);

    const int32_t nIter   = EnvInt("PROBE_N", 32);
    const int32_t mOps    = EnvInt("PROBE_M", 64);
    const int32_t nRep    = EnvInt("PROBE_REP", 4);
    const int32_t variant = EnvInt("PROBE_VARIANT", 1);   // 1 = V_S
    const int32_t sem     = EnvInt("PROBE_SEM", 0);
    const int32_t blockDim = EnvInt("PROBE_BLOCKDIM", 1); // 故意固定 1 核
    const int32_t nWarm   = EnvInt("PROBE_WARM", 40);
    const int32_t nGroups = EnvInt("PROBE_GROUPS", 20);
    const int32_t tag     = EnvInt("PROBE_TAG", 0);
    const int32_t sWork   = EnvInt("PROBE_S", 0);   // 标量工作旋钮

    // ---- K 臂列表：默认 0,1,2,3 ----
    int32_t kList[kMaxArms];
    int32_t nArms = 0;
    {
        const char *s = std::getenv("PROBE_KLIST");
        if (s == nullptr || s[0] == '\0') {
            s = "0,1,2,3";
        }
        const char *p = s;
        while (*p != '\0' && nArms < kMaxArms) {
            kList[nArms++] = static_cast<int32_t>(std::strtol(p, nullptr, 10));
            while (*p != '\0' && *p != ',') { ++p; }
            if (*p == ',') { ++p; }
        }
    }
    if (nArms <= 0) {
        std::fprintf(stderr, "[probe] bad PROBE_KLIST\n");
        return 2;
    }

    // ---- 设备侧内存 ----
    aclrtStream stream = nullptr;
    uint8_t *inDev = nullptr;
    uint8_t *outDev = nullptr;
    uint8_t *cfgDev = nullptr;

    ACL_OK(aclInit(nullptr));
    ACL_OK(aclrtSetDevice(0));
    ACL_OK(aclrtCreateStream(&stream));

    const size_t inBytes  = sizeof(float) * 2;
    const size_t outBytes = sizeof(float) * (kTotalElems + kTailElems);
    const size_t cfgBytes = sizeof(int32_t) * kCfgLen * nArms;

    ACL_OK(aclrtMalloc(reinterpret_cast<void **>(&inDev), inBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_OK(aclrtMalloc(reinterpret_cast<void **>(&outDev), outBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_OK(aclrtMalloc(reinterpret_cast<void **>(&cfgDev), cfgBytes, ACL_MEM_MALLOC_HUGE_FIRST));

    // ---- 主机侧初值 ----
    float hostIn[2] = {1.0f, 1.0f};
    ACL_OK(aclrtMemcpy(inDev, inBytes, hostIn, inBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    int32_t hostCfg[kMaxArms * kCfgLen];
    for (int32_t a = 0; a < nArms; ++a) {
        int32_t *c = &hostCfg[a * kCfgLen];
        c[0] = nIter;
        c[1] = mOps;
        c[2] = kList[a];
        c[3] = nRep;
        c[4] = variant;
        c[5] = sem;
        c[6] = tag;
        c[7] = blockDim;
        c[8] = sWork;
        for (int32_t i = 9; i < kCfgLen; ++i) {
            c[i] = 0;
        }
    }
    ACL_OK(aclrtMemcpy(cfgDev, cfgBytes, hostCfg, cfgBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    // ---- 热身 ----
    for (int32_t i = 0; i < nWarm; ++i) {
        probe_sync_do(static_cast<uint32_t>(blockDim), stream, inDev, outDev, cfgDev);
    }

    // ---- 交错采样：每轮把 nArms 个 K 臂各打一次 ----
    for (int32_t g = 0; g < nGroups; ++g) {
        for (int32_t a = 0; a < nArms; ++a) {
            probe_sync_do(static_cast<uint32_t>(blockDim), stream, inDev, outDev,
                          cfgDev + static_cast<size_t>(a) * kCfgLen * sizeof(int32_t));
        }
    }

    ACL_OK(aclrtSynchronizeStream(stream));

    // ---- 回读校验（端到端证明链没被 DCE） ----
    static float hostOut[kTotalElems + kTailElems];
    ACL_OK(aclrtMemcpy(hostOut, outBytes, outDev, outBytes, ACL_MEMCPY_DEVICE_TO_HOST));

    if (g_verbose != 0) {
        double sum = 0.0;
        for (int32_t i = 0; i < kTotalElems; ++i) {
            sum += static_cast<double>(hostOut[i]);
        }
        std::fprintf(stderr,
                     "[probe] N=%d M=%d REP=%d VAR=%d SEM=%d arms=%d warm=%d groups=%d "
                     "tile_sum=%.1f acc=%.1f tail[N,M,K,rep,var,tag]=%.0f/%.0f/%.0f/%.0f/%.0f/%.0f\n",
                     nIter, mOps, nRep, variant, sem, nArms, nWarm, nGroups, sum,
                     static_cast<double>(hostOut[kTotalElems]), static_cast<double>(hostOut[kTotalElems + 1]),
                     static_cast<double>(hostOut[kTotalElems + 2]), static_cast<double>(hostOut[kTotalElems + 3]),
                     static_cast<double>(hostOut[kTotalElems + 4]), static_cast<double>(hostOut[kTotalElems + 5]),
                     static_cast<double>(hostOut[kTotalElems + 6]));
        // tile_sum 必须 == 4096.0（元素恒为 1.0 的累加），否则说明别名被写坏
    }

    const double checkSum = static_cast<double>(hostOut[kTotalElems]);
    const int32_t rc = (checkSum > 0.0) ? 0 : 3;   // acc 必须 > 0，否则标量链被吃掉了

    ACL_OK(aclrtFree(inDev));
    ACL_OK(aclrtFree(outDev));
    ACL_OK(aclrtFree(cfgDev));
    ACL_OK(aclrtDestroyStream(stream));
    ACL_OK(aclrtResetDevice(0));
    ACL_OK(aclFinalize());

    return rc;
}
