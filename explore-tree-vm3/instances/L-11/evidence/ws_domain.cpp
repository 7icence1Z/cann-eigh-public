// L-11: 在题面约束域内穷举 host workspace 分配 vs kernel mOffEnd 需求
// 题面域（notes/启动与testcase探测-20261017.md:26）：m∈[1,1024]，n∈[1,min(m,512)]，k∈[1,64]，batch∈[1,32]
#include <cstdio>
#include <cstdint>
#include <cstddef>
#include <climits>
#include <set>

static inline uint32_t alignUp8_kernel(uint32_t x) { return (x + 7u) & ~7u; }
static inline size_t   alignUp8_host(size_t x)    { return (x + 7u) & ~(size_t)7u; }

struct R { size_t hostBytes; uint64_t endElems; int64_t diff; uint64_t maxWriteEx; };

static inline R eval(uint32_t m, uint32_t n, uint32_t k, uint32_t batch) {
    R r{};
    const size_t mp_h = alignUp8_host((size_t)m);
    r.hostBytes = (2 * (size_t)n * mp_h + 2 * (size_t)k * mp_h) * (size_t)batch * sizeof(float) + 1024;
    const uint32_t mMp = alignUp8_kernel(m);
    const uint64_t bu = batch;
    const uint64_t offAT0 = (uint64_t)n * mMp * bu;
    const uint64_t offBT  = offAT0 + (uint64_t)n * mMp * bu;
    const uint64_t offBT0 = offBT  + (uint64_t)k * mMp * bu;
    r.endElems = offBT0 + (uint64_t)k * mMp * bu;
    r.diff = (int64_t)r.hostBytes - (int64_t)(r.endElems * 4);
    // 最大 exclusive 写偏移：AT/AT0 末列整列、BT/BT0 末列整列（BT0 只读，仍算上界）
    uint64_t mw = 0;
    for (uint32_t b = 0; b < batch; ++b) {
        const uint64_t atBase  = 0 + (uint64_t)b * n * mMp;
        const uint64_t at0Base = offAT0 + (uint64_t)b * n * mMp;
        const uint64_t btBase  = offBT  + (uint64_t)b * k * mMp;
        const uint64_t bt0Base = offBT0 + (uint64_t)b * k * mMp;
        uint64_t v;
        v = atBase  + (uint64_t)(n - 1) * mMp + mMp; if (v > mw) mw = v;
        v = at0Base + (uint64_t)(n - 1) * mMp + mMp; if (v > mw) mw = v;
        v = btBase  + (uint64_t)(k - 1) * mMp + mMp; if (v > mw) mw = v;
        v = bt0Base + (uint64_t)(k - 1) * mMp + mMp; if (v > mw) mw = v;
    }
    r.maxWriteEx = mw;
    return r;
}

int main() {
    std::set<int64_t> diffs;
    int64_t minSlack = INT64_MAX, maxSlack = INT64_MIN;
    uint64_t cases = 0, overrun = 0, mpMismatch = 0, endNeMaxWrite = 0;

    // ---- A: 全域 m × 全域 k × 全域 batch × n 四档（含边界 1 与 min(m,512)）----
    for (uint32_t m = 1; m <= 1024; ++m) {
        const uint32_t nmax = (m < 512u) ? m : 512u;
        uint32_t nset[4] = {1u, nmax, (uint32_t)((nmax + 1) / 2), (nmax > 2 ? 2u : 1u)};
        for (uint32_t k = 1; k <= 64; ++k)
            for (uint32_t b = 1; b <= 32; ++b)
                for (uint32_t ni = 0; ni < 4; ++ni) {
                    uint32_t n = nset[ni];
                    R r = eval(m, n, k, b);
                    ++cases;
                    diffs.insert(r.diff);
                    int64_t slack = (int64_t)r.hostBytes - (int64_t)(r.maxWriteEx * 4);
                    if (slack < minSlack) minSlack = slack;
                    if (slack > maxSlack) maxSlack = slack;
                    if (r.maxWriteEx * 4 > r.hostBytes) ++overrun;
                    if (alignUp8_host((size_t)m) != (size_t)alignUp8_kernel(m)) ++mpMismatch;
                    if (r.maxWriteEx != r.endElems) ++endNeMaxWrite;
                }
    }
    std::printf("[A] m 1..1024 × k 1..64 × batch 1..32 × n{1,min(m,512),mid,2}: cases=%llu\n",
                (unsigned long long)cases);

    // ---- B: n 全域（1..min(m,512)）覆盖，m 取边界与稀疏档 ----
    const uint32_t ms[] = {1,2,3,4,5,7,8,9,16,31,32,33,63,64,65,127,128,129,255,256,257,
                           383,384,385,511,512,513,640,767,768,769,1000,1023,1024};
    uint64_t casesB = 0;
    for (uint32_t m : ms) {
        const uint32_t nmax = (m < 512u) ? m : 512u;
        for (uint32_t n = 1; n <= nmax; ++n)
            for (uint32_t k = 1; k <= 64; ++k)
                for (uint32_t b = 1; b <= 32; ++b) {
                    R r = eval(m, n, k, b);
                    ++casesB;
                    diffs.insert(r.diff);
                    int64_t slack = (int64_t)r.hostBytes - (int64_t)(r.maxWriteEx * 4);
                    if (slack < minSlack) minSlack = slack;
                    if (slack > maxSlack) maxSlack = slack;
                    if (r.maxWriteEx * 4 > r.hostBytes) ++overrun;
                    if (r.maxWriteEx != r.endElems) ++endNeMaxWrite;
                }
    }
    std::printf("[B] m 边界/稀疏档 × n 全域 × k 全域 × batch 全域: cases=%llu\n",
                (unsigned long long)casesB);

    std::printf("TOTAL cases=%llu\n", (unsigned long long)(cases + casesB));
    std::printf("distinct diff_bytes(host-kernel) = %zu 个: ", diffs.size());
    for (int64_t d : diffs) std::printf("%lld ", (long long)d);
    std::printf("\n");
    std::printf("slack(hostBytes - maxWriteEx*4): min=%lld max=%lld\n",
                (long long)minSlack, (long long)maxSlack);
    std::printf("overrun_cases=%llu  mp_mismatch=%llu  maxWriteEx!=mOffEnd=%llu\n",
                (unsigned long long)overrun, (unsigned long long)mpMismatch,
                (unsigned long long)endNeMaxWrite);
    return 0;
}
