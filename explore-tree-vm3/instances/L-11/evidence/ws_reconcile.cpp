// L-11: host workspace 公式 vs kernel mOffEnd 对账
// 复刻 host(/tmp/vm3-L-11/lstsq/submit/code/op_host/linalg_lstsq.cpp:52-54)
//      kernel(/tmp/vm3-L-11/lstsq/submit/code/op_kernel/linalg_lstsq.cpp:35-48)
#include <cstdio>
#include <cstdint>
#include <cstddef>
#include <climits>
#include <vector>
#include <string>

static inline uint32_t alignUp8_kernel(uint32_t x) { return (x + 7u) & ~7u; }   // kernel: uint32 运算
static inline size_t   alignUp8_host(size_t x)    { return (x + 7u) & ~(size_t)7u; } // host: size_t

struct Res {
    size_t hostBytes;
    uint64_t kernelEnd;    // 元素数
    uint64_t kernelBytes;
    int64_t  diff;         // hostBytes - kernelBytes
    uint64_t maxWriteEx;   // 所有 DataCopyPad 写入的最大 exclusive 元素偏移
};

static Res eval(uint32_t m, uint32_t n, uint32_t k, uint32_t batch) {
    Res r{};
    // ---- host ----
    const size_t mp_h = alignUp8_host((size_t)m);
    r.hostBytes = (2 * (size_t)n * mp_h + 2 * (size_t)k * mp_h) * (size_t)batch * sizeof(float) + 1024;
    // ---- kernel ----
    const uint32_t mMp = alignUp8_kernel(m);
    const uint64_t batchU = (uint64_t)batch;
    const uint64_t offAT  = 0;
    const uint64_t offAT0 = (uint64_t)n * mMp * batchU;
    const uint64_t offBT  = offAT0 + (uint64_t)n * mMp * batchU;
    const uint64_t offBT0 = offBT  + (uint64_t)k * mMp * batchU;
    const uint64_t offEnd = offBT0 + (uint64_t)k * mMp * batchU;
    r.kernelEnd = offEnd;
    r.kernelBytes = offEnd * sizeof(float);
    r.diff = (int64_t)r.hostBytes - (int64_t)r.kernelBytes;

    // ---- 模拟 kernel 实际写入区间 ----
    // 1) 转置 A: 每行块 i0, 写 Re 个元素到 atBase + c*mMp + i0 (c<n)，回写整列时 cpCol=mMp
    //    最大 exclusive = offAT0 + (n-1)*mMp + mMp = offAT0  (同理 AT)
    // 2) 转置 B: 最大 exclusive = offBT0
    // 3) QR 列回写: atBase/btBase + c*mMp，长度 mMp（整列）
    //    -> AT 区最大 offAT0；BT 区最大 offBT0；BT0 区仅读
    uint64_t mw = 0;
    for (uint32_t b = 0; b < batch; ++b) {
        const uint64_t atBase  = offAT  + (uint64_t)b * n * mMp;
        const uint64_t at0Base = offAT0 + (uint64_t)b * n * mMp;
        const uint64_t btBase  = offBT  + (uint64_t)b * k * mMp;
        const uint64_t bt0Base = offBT0 + (uint64_t)b * k * mMp;
        auto upd = [&](uint64_t v) { if (v > mw) mw = v; };
        upd(atBase  + (uint64_t)(n - 1) * mMp + mMp);   // 整列写
        upd(at0Base + (uint64_t)(n - 1) * mMp + mMp);
        upd(btBase  + (uint64_t)(k - 1) * mMp + mMp);
        upd(bt0Base + (uint64_t)(k - 1) * mMp + mMp);
    }
    r.maxWriteEx = mw;
    return r;
}

int main() {
    std::vector<uint32_t> ms = {1,2,3,7,8,9,15,16,17,31,32,33,63,64,65,127,128,129,255,256,257,
                                511,512,513,1000,1023,1024,1025,4096,100000};
    std::vector<uint32_t> ns = {1,2,3,7,8,9,16,64,255,256,257,512};
    std::vector<uint32_t> ks = {1,2,8,9,64,256};
    std::vector<uint32_t> bs = {1,2,3,7,32};

    int64_t minDiff = INT64_MAX, maxDiff = INT64_MIN;
    int64_t minSlack = INT64_MAX;         // hostBytes - maxWriteEx*4
    uint64_t count = 0, mismatchMp = 0, writeBeyondHost = 0, writeBeyondKernel = 0;
    std::vector<std::string> examples;

    for (uint32_t m : ms) for (uint32_t n : ns) for (uint32_t k : ks) for (uint32_t b : bs) {
        Res r = eval(m, n, k, b);
        ++count;
        if (r.diff < minDiff) minDiff = r.diff;
        if (r.diff > maxDiff) maxDiff = r.diff;
        int64_t slack = (int64_t)r.hostBytes - (int64_t)(r.maxWriteEx * sizeof(float));
        if (slack < minSlack) minSlack = slack;
        if (r.maxWriteEx * sizeof(float) > r.hostBytes) ++writeBeyondHost;
        if (r.maxWriteEx > r.kernelEnd) ++writeBeyondKernel;
        // 两侧 mp 定义是否一致（常规域）
        if (alignUp8_host((size_t)m) != (size_t)alignUp8_kernel(m)) ++mismatchMp;
        if (examples.size() < 8 && b == 1) {
            char buf[320];
            std::snprintf(buf, sizeof buf,
                "m=%u n=%u k=%u b=%u | mp_host=%zu mp_kernel=%u | host=%zuB kernel_end=%lluB(%llu elems) | diff=%lldB | maxWriteEx=%llu elems (end=%llu) | slack_vs_maxWrite=%lldB",
                m, n, k, b, alignUp8_host((size_t)m), alignUp8_kernel(m),
                r.hostBytes, (unsigned long long)r.kernelBytes, (unsigned long long)r.kernelEnd,
                (long long)r.diff, (unsigned long long)r.maxWriteEx,
                (unsigned long long)r.kernelEnd, (long long)slack);
            examples.push_back(buf);
        }
    }

    std::printf("== 常规域枚举 (%llu 组) ==\n", (unsigned long long)count);
    for (auto &e : examples) std::printf("  %s\n", e.c_str());
    std::printf("count=%llu\n", (unsigned long long)count);
    std::printf("diff_bytes(host-kernel) min=%lld max=%lld (应为恒 1024)\n", (long long)minDiff, (long long)maxDiff);
    std::printf("slack 最小值(hostBytes - maxWriteEx*4)=%lld B\n", (long long)minSlack);
    std::printf("mismatch_mp_host_vs_kernel=%llu\n", (unsigned long long)mismatchMp);
    std::printf("write_beyond_host=%llu write_beyond_kernel_end=%llu\n",
                (unsigned long long)writeBeyondHost, (unsigned long long)writeBeyondKernel);

    // 关键样例（与真机 testcase 量级一致）
    struct { uint32_t m,n,k,b; } key[] = {
        {512,256,8,1}, {512,256,8,3}, {512,256,8,32},
        {513,256,8,1}, {511,256,8,1}, {64,1,8,3}, {1000,255,9,2},
        {1,1,1,1}, {7,7,7,7}, {4096,512,256,4}
    };
    std::printf("\n== 关键样例 ==\n");
    for (auto &c : key) {
        Res r = eval(c.m, c.n, c.k, c.b);
        std::printf("m=%u n=%u k=%u b=%u | mp=%zu | host=%zuB kernel_end=%llu elems=%lluB | diff=%lldB | maxWriteEx=%llu elems | host_slack=%lldB\n",
            c.m, c.n, c.k, c.b, alignUp8_host((size_t)c.m), r.hostBytes,
            (unsigned long long)r.kernelEnd, (unsigned long long)r.kernelBytes,
            (long long)r.diff, (unsigned long long)r.maxWriteEx,
            (long long)((int64_t)r.hostBytes - (int64_t)(r.maxWriteEx * 4)));
    }

    // alignUp8 单独影响：若 kernel 用 m 而 host 用 alignUp8(m)，差多少
    std::printf("\n== alignUp8 pad 影响（假设一侧漏乘 mp 用 m）==\n");
    for (uint32_t m : {1u,7u,8u,9u,511u,512u,513u,1000u}) {
        const uint32_t n = 256, k = 8, b = 1;
        size_t mp = alignUp8_host(m);
        int64_t padElems = (int64_t)(2 * (size_t)n * mp + 2 * (size_t)k * mp) * b - (int64_t)(2 * (size_t)n * m + 2 * (size_t)k * m) * b;
        std::printf("m=%u -> mp=%zu(mp-m=%zu) 仅A/B列pad的元素差=%lld elems = %lld B\n",
            m, mp, mp - m, (long long)padElems, (long long)(padElems * 4));
    }

    // 理论溢出域：kernel alignUp8 为 uint32，m>=2^32-7 时 (x+7) 回绕
    std::printf("\n== uint32 回绕边界（kernel alignUp8 vs host size_t 对齐）==\n");
    for (uint64_t m = 0xFFFFFFF8ull; m <= 0xFFFFFFFFull; ++m) {
        uint32_t mk = alignUp8_kernel((uint32_t)m);
        size_t   mh = alignUp8_host((size_t)m);
        std::printf("m=0x%llx kernel_mp=%u host_mp=%zu %s\n",
            (unsigned long long)m, mk, mh, (mh != (size_t)mk) ? "<== MISMATCH" : "ok");
    }
    return 0;
}
