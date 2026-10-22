// 折叠探针：比较"直接成员表达式"与"恒假分支中介变量"在 -O2 下能否被常量折叠。
// 仅用于观测编译器行为，不属于提交代码。
#include <cstdint>
#include <cstdio>

volatile uint32_t g_sink;

__attribute__((noinline)) void InitBuffer(uint32_t len) { g_sink = len; }

struct Tiling {
    uint32_t m, n, k;
};

__attribute__((noinline)) void baseline(const Tiling &t) {
    const uint32_t mp = (t.m + 7u) & ~7u;
    InitBuffer(mp * 4u + 32u);
    InitBuffer((t.n * t.k + 7u) / 8u * 32u + 32u);
}

__attribute__((noinline)) void variant(const Tiling &t) {
    const uint32_t mp = (t.m + 7u) & ~7u;
    const uint32_t rtA = (t.m == 0x7fffffffu) ? 1u : mp;
    const uint32_t rtN = (t.n == 0x7fffffffu) ? 1u : t.n;
    const uint32_t rtK = (t.k == 0x7fffffffu) ? 1u : t.k;
    InitBuffer(rtA * 4u + 32u);
    InitBuffer((rtN * rtK + 7u) / 8u * 32u + 32u);
}

int main() {
    Tiling t{16, 8, 4};
    baseline(t);
    variant(t);
    std::printf("%u\n", (unsigned)g_sink);
    return 0;
}
