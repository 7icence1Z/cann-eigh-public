// L-04 仿真：AscendC UB 布局 + tSol 容量/写入索引 越界检测
//
// 模型（Ascend910B1 AIV, UB = 192 KiB）:
//   TPipe::InitBuffer(TBuf&, len_bytes)  —— len 为字节数，实际占用 = roundUp(len, 32)
//   分配按声明顺序、每个 buffer 起始 32B 对齐
//   LocalTensor<float>::SetValue(idx) 写字节 [idx*4, idx*4+4)，GetValue 读同区间
//   DataCopyPad(dst, src, n*sizeof(float)) 从 buffer 起点连续读 n*4 字节
//
// 检测手段：
//   1) 每个 buffer 后放 64B canary(0xA5)，全部写操作完成后校验 canary 未被改写
//   2) 记录 tSol 上写入/读取的最大字节偏移，与 InitBuffer 分配区间比较
//   3) 反事实对照：把公式改成 ceil(n*k/8)*4+32（假设"32 其实是 4"的错误解读），
//      若假设成立则应当看到越界 —— 证明检测器有效（positive control）
//
// build: g++ -O2 -std=c++17 sim_ub_layout.cpp -o sim_ub_layout

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>

static constexpr uint32_t UB_BYTES = 192u * 1024u;
static constexpr uint32_t CANARY = 64u;
static constexpr uint8_t CANARY_BYTE = 0xA5u;

static uint32_t alignUp(uint32_t x, uint32_t a) { return (x + a - 1u) & ~(a - 1u); }

struct Buf {
    std::string name;
    uint32_t off;      // 相对 UB 基址
    uint32_t len;      // 声明长度（字节）
    uint32_t span;     // 实际占用（32B 对齐后）
};

struct Sim {
    std::vector<uint8_t> ub;
    std::vector<Buf> bufs;
    uint32_t cur = 0;
    uint64_t maxWriteInSol = 0;   // tSol 上写入到的最大结束字节
    uint64_t maxReadInSol = 0;
    uint32_t tSolOff = 0, tSolSpan = 0;
    int violations = 0;

    Sim() : ub(UB_BYTES + 4096, 0x00) {}

    const Buf& add(const std::string& n, uint32_t len) {
        uint32_t span = alignUp(len, 32u);
        Buf b{n, cur, len, span};
        bufs.push_back(b);
        cur += span;
        // canary 紧接着放在 span 之后（模拟相邻 buffer 的用户数据区）
        std::memset(&ub[cur], CANARY_BYTE, CANARY);
        return bufs.back();
    }

    void resetCanary(const Buf& b) {
        std::memset(&ub[b.off + b.span], CANARY_BYTE, CANARY);
    }

    bool canaryIntact(const Buf& b) const {
        for (uint32_t i = 0; i < CANARY; ++i)
            if (ub[b.off + b.span + i] != CANARY_BYTE) return false;
        return true;
    }

    // 写 float：idx 元素
    void setFloat(uint32_t baseOff, uint32_t idx, float v, const char* who) {
        uint64_t o = (uint64_t)baseOff + (uint64_t)idx * 4u;
        std::memcpy(&ub[o], &v, 4);
        if (baseOff == tSolOff) maxWriteInSol = std::max<uint64_t>(maxWriteInSol, o - tSolOff + 4u);
        (void)who;
    }
    float getFloat(uint32_t baseOff, uint32_t idx) const {
        float v = 0.f;
        std::memcpy(&v, &ub[(uint64_t)baseOff + (uint64_t)idx * 4u], 4);
        return v;
    }
    void readSpan(uint32_t baseOff, uint32_t bytes) {
        if (baseOff == tSolOff) maxReadInSol = std::max<uint64_t>(maxReadInSol, bytes);
        // 真正触碰内存，暴露越界读（ASAN 下可捕获）
        volatile uint8_t sink = 0;
        for (uint32_t i = 0; i < bytes; ++i) sink ^= ub[(uint64_t)baseOff + i];
        (void)sink;
    }
};

struct Result {
    std::string tag, formula;
    uint32_t n, k, nk;
    uint32_t allocDeclared, allocSpan, need;
    uint64_t maxWriteEnd, maxReadBytes;
    bool canaryOk;
    bool solOverflow;
    uint32_t ubTotal;
};

static Result run(uint32_t n, uint32_t k, const char* tag, bool realisticFormula) {
    Sim s;
    const uint32_t R = 8u;
    const uint32_t mp = alignUp(((768u > 768u) ? 768u : 768u), 8u); // 用平台最大 m 场景对齐；下面按实际 m 重设
    // 用平台最大档 m 参与 UB 布局（m=768 最坏情况）——容量结论与 m 无关，但更贴近真机
    const uint32_t m = 768u, mMp = alignUp(m, 8u);

    const Buf bRow = s.add("tRow", ((R * n + 7u) & ~7u) * 4u + 32u);
    const Buf bT   = s.add("tT", (alignUp(R, 8u) * n) * 4u + 32u);
    const Buf bCol = s.add("tCol", mMp * 4u + 32u);
    const Buf bC   = s.add("tC", mMp * 4u + 32u);
    const Buf bV   = s.add("tV", mMp * 4u + 32u);
    const Buf bX   = s.add("tX", mMp * 4u + 32u);

    uint32_t solLen;
    if (realisticFormula) {
        solLen = (n * k + 7u) / 8u * 32u + 32u;            // 源码 linalg_lstsq.cpp:64
    } else {
        solLen = ((n * k + 7u) / 8u) * 4u + 32u;           // 反事实：漏乘 32
    }
    const Buf bSol = s.add("tSol", solLen);
    s.tSolOff = bSol.off;
    s.tSolSpan = bSol.span;
    (void)bRow; (void)bT; (void)bCol; (void)bC; (void)bV; (void)bX;

    // ---- 复现 kernel 的真实写入序列（回代段 :250-272）----
    // 外层 c∈[0,k)，内层 i∈[0,n)：ubSol.SetValue(i*k+c, x)
    float acc = 0.f;
    for (uint32_t c = 0; c < k; ++c) {
        for (uint32_t i = 0; i < n; ++i) {
            s.setFloat(bSol.off, (uint32_t)((uint64_t)i * k + c), acc += 1.0f, "SetValue");
        }
    }
    // DataCopyPad 读 n*k*4 字节（:279 cpS）
    s.readSpan(bSol.off, n * k * 4u);

    Result r;
    r.tag = tag;
    r.formula = realisticFormula ? "((n*k+7)/8)*32+32" : "((n*k+7)/8)*4+32";
    r.n = n; r.k = k; r.nk = n * k;
    r.allocDeclared = solLen;
    r.allocSpan = bSol.span;
    r.need = n * k * 4u;
    r.maxWriteEnd = s.maxWriteInSol;
    r.maxReadBytes = s.maxReadInSol;
    r.canaryOk = s.canaryIntact(bSol);
    r.solOverflow = (s.maxWriteInSol > bSol.len) || (s.maxReadInSol > bSol.len) || !r.canaryOk;
    r.ubTotal = s.cur;
    return r;
}

int main() {
    struct Case { uint32_t n, k; const char* tag; };
    const Case plat[] = {{16, 4, "G1"}, {64, 4, "G2b"}, {96, 4, "G2a"}, {256, 4, "G3b"}, {384, 4, "G3a"}};
    const Case odd[]  = {{1, 1, "B_m1n1"}, {1, 4, "B_n1"}, {3, 3, "synth3x3"}, {48, 1, "B_k1"}, {64, 64, "B_k64"}};

    printf("== A) 真实公式 ((n*k+7)/8)*32+32 ==\n");
    printf("%-9s %5s %4s %7s %9s %9s %9s %9s %10s %9s %7s\n",
           "tag", "n", "k", "n*k", "alloc", "span", "need", "maxWrite", "maxReadB", "canaryOK", "OVERFLOW");
    int bad = 0;
    for (const auto& c : plat) {
        Result r = run(c.n, c.k, c.tag, true);
        printf("%-9s %5u %4u %7u %9u %9u %9u %9llu %10llu %9s %7s\n",
               c.tag, r.n, r.k, r.nk, r.allocDeclared, r.allocSpan, r.need,
               (unsigned long long)r.maxWriteEnd, (unsigned long long)r.maxReadBytes,
               r.canaryOk ? "yes" : "NO", r.solOverflow ? "YES" : "no");
        if (r.solOverflow) ++bad;
    }
    for (const auto& c : odd) {
        Result r = run(c.n, c.k, c.tag, true);
        printf("%-9s %5u %4u %7u %9u %9u %9u %9llu %10llu %9s %7s\n",
               c.tag, r.n, r.k, r.nk, r.allocDeclared, r.allocSpan, r.need,
               (unsigned long long)r.maxWriteEnd, (unsigned long long)r.maxReadBytes,
               r.canaryOk ? "yes" : "NO", r.solOverflow ? "YES" : "no");
        if (r.solOverflow) ++bad;
    }
    printf("[A] overflow cases = %d\n\n", bad);

    printf("== B) 反事实公式 ((n*k+7)/8)*4+32（阳性对照：检测器必须报警）==\n");
    printf("%-9s %7s %9s %9s %9s %10s %7s\n", "tag", "n*k", "alloc", "need", "maxWrite", "canaryOK", "OVERFLOW");
    int bad2 = 0;
    for (const auto& c : plat) {
        Result r = run(c.n, c.k, c.tag, false);
        printf("%-9s %7u %9u %9u %9llu %10s %7s\n", c.tag, r.nk, r.allocDeclared, r.need,
               (unsigned long long)r.maxWriteEnd, r.canaryOk ? "yes" : "NO",
               r.solOverflow ? "YES" : "no");
        if (r.solOverflow) ++bad2;
    }
    printf("[B] overflow cases = %d（期望 = 5，证明检测器有效）\n\n", bad2);
    printf("RESULT: realistic_formula_overflow=%d ; positive_control_overflow=%d ; "
           "verdict=%s\n",
           bad, bad2,
           (bad == 0 && bad2 == 5) ? "ALLOC_SUFFICIENT(假设被证伪)" : "SIM_INCONCLUSIVE");
    return (bad == 0 && bad2 == 5) ? 0 : 1;
}
