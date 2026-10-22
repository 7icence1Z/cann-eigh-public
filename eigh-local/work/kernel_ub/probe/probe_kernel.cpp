// probe_kernel.cpp —— Ascend C Vector API 探针 kernel（CPU 域孪生）
//
// 目的：只回答「哪些 Vector API 在 CPU 孪生里能编译+链接+跑出正确值」以及
//       「Gather 的 srcOffset / srcBaseAddr 单位是字节还是元素」。
// 本文件是一次性验证件，不参与算子提交。
//
// 【设计】host 侧每次只跑 **一个** testId（经 GM 传入），因为
//   ASCENDC_CPU_DEBUG=1 下 assert 会 abort 整个进程；一次跑一个 test 可以让
//   「某个 API 崩了」不污染其它 API 的结论。
//
// 【结果回收】每个 test 写进 GM out 的独立槽位：out[test*SLOT + 0] = n（已写入的元素个数），
//   out[test*SLOT + 1 .. 1+n-1] = 结果值。槽位为 0 表示该 test 没有产出（kernel 死了）。
#include "kernel_operator.h"

using namespace AscendC;

namespace {

constexpr int64_t SLOT = 512;  // floats reserved in GM per test id
constexpr float DONE_SENTINEL = 777.0f;  // 写在槽位最后一格，标记「整槽写完」

// 把 UB tensor 的前 n 个元素搬到 GM 槽位 test
__aicore__ inline void Emit(__gm__ float* out, int test, const LocalTensor<float>& t, int64_t n,
                            const char* tag) {
    __gm__ float* p = out + (int64_t)test * SLOT;
    for (int64_t i = 0; i < n; ++i) p[1 + i] = t.GetValue(i);
    p[0] = (float)n;
    p[SLOT - 1] = DONE_SENTINEL;  // 最后写，host 用它判定「本槽确实被完整写出」
    if (n <= 16) {  // 小样本直接 kernel 域 printf，便于人眼核对
        printf("[kernel] %s n=%d :", tag, (int)n);
        for (int64_t i = 0; i < n; ++i) printf(" %.4f", t.GetValue(i));
        printf("\n");
    }
}

// 只写一个标量结果（用于 ReduceSum 这类 1 元素输出）
__aicore__ inline void EmitScalar(__gm__ float* out, int test, float v, const char* tag) {
    __gm__ float* p = out + (int64_t)test * SLOT;
    p[1] = v;
    p[0] = 1.0f;
    p[SLOT - 1] = DONE_SENTINEL;
    printf("[kernel] %s = %.6f\n", tag, v);
}

// 大 count 用：只回传 6 个采样点（首/中/尾），既能看出整段是否被算到，又不用搬全量
__aicore__ inline void EmitSample(__gm__ float* out, int test, const LocalTensor<float>& t,
                                  int64_t n, const char* tag) {
    const int64_t idx[6] = {0, 1, n / 2, n / 2 + 1, n - 2, n - 1};
    __gm__ float* p = out + (int64_t)test * SLOT;
    for (int i = 0; i < 6; ++i) p[1 + i] = t.GetValue(idx[i]);
    p[0] = 6.0f;
    p[SLOT - 1] = DONE_SENTINEL;
    printf("[kernel] %s n=%d idx:val =", tag, (int)n);
    for (int i = 0; i < 6; ++i) printf(" %d:%g", (int)idx[i], t.GetValue(idx[i]));
    printf("\n");
}

// 大 count 的 Gather 用：src 保持很小（256 个 float），offset 循环指回 src，
// 于是期望值 d[i] == i%256 —— 既能全量校验每一格，又不吃 UB 容量。
// 这样就**把 count 上限（L2 的 repeatTime 拆分）与 UB 容量上限解耦**了。
__aicore__ inline void EmitGatherSummary(__gm__ float* out, int test, const LocalTensor<float>& d,
                                         int64_t n, int64_t period, const char* tag) {
    int64_t nmis = 0, first = -1, last = -1;
    for (int64_t i = 0; i < n; ++i) {
        const float got = d.GetValue(i);
        const float exp = (float)(i % period);
        if (got != exp) { ++nmis; if (first < 0) first = i; last = i; }
    }
    __gm__ float* p = out + (int64_t)test * SLOT;
    p[1] = (float)n;
    p[2] = (float)nmis;
    p[3] = (float)first;
    p[4] = (float)last;
    p[5] = d.GetValue(16318 % n);
    p[6] = d.GetValue(16319 % n);
    p[7] = d.GetValue(16320 % n);
    p[8] = d.GetValue(n - 1);
    p[0] = 8.0f;
    p[SLOT - 1] = DONE_SENTINEL;
    printf("[kernel] %s n=%d nmis=%d first=%d last=%d d[16318,16319,16320,n-1]=(%g,%g,%g,%g)\n", tag,
           (int)n, (int)nmis, (int)first, (int)last, d.GetValue(16318 % n), d.GetValue(16319 % n),
           d.GetValue(16320 % n), d.GetValue(n - 1));
}

// SRCBIG: 大 count 用的小 src
constexpr int64_t SRCBIG = 256;

// src[i] = i 的斜坡（值 == 元素下标，便于直接读出"读到了第几个元素"）
template <typename T>
__aicore__ inline void Ramp(T& t, int64_t n) {
    for (int64_t i = 0; i < n; ++i) t.SetValue(i, (float)i);
}

}  // namespace

extern "C" __global__ __aicore__ void probe(GM_ADDR out, GM_ADDR ctrl, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);  // 只让 AIV 跑，避免 AIC 重复写 GM
    (void)tiling;

    const int32_t testId = ((__gm__ int32_t*)ctrl)[0];
    __gm__ float* OUT = (__gm__ float*)out;

    // ★ 只有 AIV 进程计算并写 GM。
    //   实测：即便声明了 KERNEL_TASK_TYPE_AIV_ONLY，CPU 孪生仍会 fork 出 AIC_0 进程，
    //   该进程里所有 Vector 指令都是空操作 —— 但我们的 Emit 会照写全 0，
    //   从而用 0 覆盖 AIV 的正确结果（写竞争）。故此处必须显式门控。
    if ASCEND_IS_AIV {
    TPipe pipe;

    switch (testId) {
    // ======================= Q1: elementwise =======================
    case 0: {  // Adds
        TBuf<TPosition::VECCALC> bx, bd;
        pipe.InitBuffer(bx, 64 * sizeof(float));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto x = bx.Get<float>(), d = bd.Get<float>();
        for (int i = 0; i < 8; ++i) x.SetValue(i, (float)(i + 1));  // 1..8
        Adds(d, x, 2.5f, 8);
        Emit(OUT, 0, d, 8, "Adds(x=1..8, +2.5)");
        break;
    }
    case 1: {  // Muls
        TBuf<TPosition::VECCALC> bx, bd;
        pipe.InitBuffer(bx, 64 * sizeof(float));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto x = bx.Get<float>(), d = bd.Get<float>();
        for (int i = 0; i < 8; ++i) x.SetValue(i, (float)(i + 1));
        Muls(d, x, -2.0f, 8);
        Emit(OUT, 1, d, 8, "Muls(x=1..8, *-2)");
        break;
    }
    case 2: {  // Add
        TBuf<TPosition::VECCALC> bx, by, bd;
        pipe.InitBuffer(bx, 64 * sizeof(float));
        pipe.InitBuffer(by, 64 * sizeof(float));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto x = bx.Get<float>(), y = by.Get<float>(), d = bd.Get<float>();
        for (int i = 0; i < 8; ++i) { x.SetValue(i, (float)(i + 1)); y.SetValue(i, (float)(10 * i)); }
        Add(d, x, y, 8);
        Emit(OUT, 2, d, 8, "Add(x=1..8, y=0,10,..70)");
        break;
    }
    case 3: {  // Sub
        TBuf<TPosition::VECCALC> bx, by, bd;
        pipe.InitBuffer(bx, 64 * sizeof(float));
        pipe.InitBuffer(by, 64 * sizeof(float));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto x = bx.Get<float>(), y = by.Get<float>(), d = bd.Get<float>();
        for (int i = 0; i < 8; ++i) { x.SetValue(i, (float)(i + 1)); y.SetValue(i, (float)(10 * i)); }
        Sub(d, y, x, 8);  // y - x
        Emit(OUT, 3, d, 8, "Sub(y - x)");
        break;
    }
    case 4: {  // Mul
        TBuf<TPosition::VECCALC> bx, by, bd;
        pipe.InitBuffer(bx, 64 * sizeof(float));
        pipe.InitBuffer(by, 64 * sizeof(float));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto x = bx.Get<float>(), y = by.Get<float>(), d = bd.Get<float>();
        for (int i = 0; i < 8; ++i) { x.SetValue(i, (float)(i + 1)); y.SetValue(i, (float)(10 * i)); }
        Mul(d, x, y, 8);
        Emit(OUT, 4, d, 8, "Mul(x * y)");
        break;
    }
    case 5: {  // Duplicate
        TBuf<TPosition::VECCALC> bd;
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto d = bd.Get<float>();
        Duplicate(d, 7.5f, 8);
        Emit(OUT, 5, d, 8, "Duplicate(7.5, 8)");
        break;
    }
    case 6: {  // Sqrt
        TBuf<TPosition::VECCALC> bx, bd;
        pipe.InitBuffer(bx, 64 * sizeof(float));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto x = bx.Get<float>(), d = bd.Get<float>();
        for (int i = 0; i < 8; ++i) x.SetValue(i, (float)(i * i));  // 0,1,4,...,49
        Sqrt(d, x, 8);
        Emit(OUT, 6, d, 8, "Sqrt(0,1,4,..49)");
        break;
    }
    case 7: {  // Abs
        TBuf<TPosition::VECCALC> bx, bd;
        pipe.InitBuffer(bx, 64 * sizeof(float));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto x = bx.Get<float>(), d = bd.Get<float>();
        const float v[8] = {-3.f, 2.f, -1.f, 0.f, 4.5f, -4.5f, 7.f, -8.f};
        for (int i = 0; i < 8; ++i) x.SetValue(i, v[i]);
        Abs(d, x, 8);
        Emit(OUT, 7, d, 8, "Abs(-3,2,-1,0,4.5,-4.5,7,-8)");
        break;
    }
    case 8: {  // Max
        TBuf<TPosition::VECCALC> ba, bb, bd;
        pipe.InitBuffer(ba, 64 * sizeof(float));
        pipe.InitBuffer(bb, 64 * sizeof(float));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto a = ba.Get<float>(), b = bb.Get<float>(), d = bd.Get<float>();
        const float va[4] = {1.f, 5.f, 3.f, 7.f}, vb[4] = {4.f, 2.f, 3.f, 0.f};
        for (int i = 0; i < 4; ++i) { a.SetValue(i, va[i]); b.SetValue(i, vb[i]); }
        Max(d, a, b, 4);
        Emit(OUT, 8, d, 4, "Max(a,b)");
        break;
    }
    case 9: {  // Min
        TBuf<TPosition::VECCALC> ba, bb, bd;
        pipe.InitBuffer(ba, 64 * sizeof(float));
        pipe.InitBuffer(bb, 64 * sizeof(float));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto a = ba.Get<float>(), b = bb.Get<float>(), d = bd.Get<float>();
        const float va[4] = {1.f, 5.f, 3.f, 7.f}, vb[4] = {4.f, 2.f, 3.f, 0.f};
        for (int i = 0; i < 4; ++i) { a.SetValue(i, va[i]); b.SetValue(i, vb[i]); }
        Min(d, a, b, 4);
        Emit(OUT, 9, d, 4, "Min(a,b)");
        break;
    }
    // ======================= Q1: reduce =======================
    case 10: {  // WholeReduceSum Level-0, count-mask form
        TBuf<TPosition::VECCALC> bx, bd;
        pipe.InitBuffer(bx, 256 * sizeof(float));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto x = bx.Get<float>(), d = bd.Get<float>();
        for (int i = 0; i < 8; ++i) x.SetValue(i, (float)(i + 1));  // 1..8, sum=36
        // mask = element COUNT (count mode), repeatTime=1, dstRepStride=1(block),
        // srcBlkStride=1, srcRepStride=8
        WholeReduceSum(d, x, (int32_t)8, 1, 1, 1, 8);
        EmitScalar(OUT, 10, d.GetValue(0), "WholeReduceSum(1..8)");
        break;
    }
    case 11: {  // ReduceSum Level-2 count form, real tmp buffer
        TBuf<TPosition::VECCALC> bx, btmp, bd;
        pipe.InitBuffer(bx, 256 * sizeof(float));
        pipe.InitBuffer(btmp, 256 * sizeof(float));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto x = bx.Get<float>(), tmp = btmp.Get<float>(), d = bd.Get<float>();
        for (int i = 0; i < 8; ++i) x.SetValue(i, (float)(i + 1));
        ReduceSum(d, x, tmp, 8);
        EmitScalar(OUT, 11, d.GetValue(0), "ReduceSum(tmp=256f, 1..8)");
        break;
    }
    case 12: {  // ReduceSum Level-2 with a 1-ELEMENT tmp buffer (probe real tmp requirement)
        TBuf<TPosition::VECCALC> bx, btmp, bd;
        pipe.InitBuffer(bx, 256 * sizeof(float));
        pipe.InitBuffer(btmp, 1 * sizeof(float));  // deliberately tiny
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto x = bx.Get<float>(), tmp = btmp.Get<float>(), d = bd.Get<float>();
        for (int i = 0; i < 8; ++i) x.SetValue(i, (float)(i + 1));
        ReduceSum(d, x, tmp, 8);
        EmitScalar(OUT, 12, d.GetValue(0), "ReduceSum(tmp=1f, 1..8)");
        break;
    }
    case 13: {  // ReduceSum count=1000 (crosses many repeats)
        TBuf<TPosition::VECCALC> bx, btmp, bd;
        pipe.InitBuffer(bx, 1024 * sizeof(float));
        pipe.InitBuffer(btmp, 1024 * sizeof(float));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto x = bx.Get<float>(), tmp = btmp.Get<float>(), d = bd.Get<float>();
        for (int i = 0; i < 1000; ++i) x.SetValue(i, 1.0f);
        ReduceSum(d, x, tmp, 1000);  // expect 1000
        EmitScalar(OUT, 13, d.GetValue(0), "ReduceSum(1000 x 1.0)");
        break;
    }

    // ======================= Q2: Gather (THE decisive ones) =======================
    // 每个 case 里 src[i] = i，于是 dst[j] 的数值 == 被读到的元素下标，
    // 「元素单位」和「字节单位」两种假设给出的数值不同，直接对照即可判。
    case 20: {  // offsets {0,8,16,24} count 4
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 512 * sizeof(float));
        pipe.InitBuffer(bo, 64 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 512);
        const uint32_t off[4] = {0, 8, 16, 24};
        for (int i = 0; i < 4; ++i) o.SetValue(i, off[i]);
        Gather(d, s, o, 0, (uint32_t)4);
        Emit(OUT, 20, d, 4, "Gather off{0,8,16,24}");
        break;
    }
    case 21: {  // offsets {0,32,64,96} count 4
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 512 * sizeof(float));
        pipe.InitBuffer(bo, 64 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 512);
        const uint32_t off[4] = {0, 32, 64, 96};
        for (int i = 0; i < 4; ++i) o.SetValue(i, off[i]);
        Gather(d, s, o, 0, (uint32_t)4);
        Emit(OUT, 21, d, 4, "Gather off{0,32,64,96}");
        break;
    }
    case 22: {  // srcBaseAddr = 32, offsets {0,4,8,12}
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 512 * sizeof(float));
        pipe.InitBuffer(bo, 64 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 512);
        const uint32_t off[4] = {0, 4, 8, 12};
        for (int i = 0; i < 4; ++i) o.SetValue(i, off[i]);
        Gather(d, s, o, 32, (uint32_t)4);
        Emit(OUT, 22, d, 4, "Gather base=32 off{0,4,8,12}");
        break;
    }
    case 23: {  // control for case 22: srcBaseAddr = 0
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 512 * sizeof(float));
        pipe.InitBuffer(bo, 64 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 512);
        const uint32_t off[4] = {0, 4, 8, 12};
        for (int i = 0; i < 4; ++i) o.SetValue(i, off[i]);
        Gather(d, s, o, 0, (uint32_t)4);
        Emit(OUT, 23, d, 4, "Gather base=0 off{0,4,8,12}");
        break;
    }
    case 24: {  // non-monotonic offsets: are offsets really applied per output slot?
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 512 * sizeof(float));
        pipe.InitBuffer(bo, 64 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 512);
        const uint32_t off[4] = {8, 0, 16, 4};
        for (int i = 0; i < 4; ++i) o.SetValue(i, off[i]);
        Gather(d, s, o, 0, (uint32_t)4);
        Emit(OUT, 24, d, 4, "Gather off{8,0,16,4}");
        break;
    }
    case 25: {  // duplicate offsets
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 512 * sizeof(float));
        pipe.InitBuffer(bo, 64 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 512);
        const uint32_t off[4] = {12, 12, 12, 12};
        for (int i = 0; i < 4; ++i) o.SetValue(i, off[i]);
        Gather(d, s, o, 0, (uint32_t)4);
        Emit(OUT, 25, d, 4, "Gather off{12,12,12,12}");
        break;
    }
    case 26: {  // large stride: {0,128,256,384} -> element vs byte differ 4x
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 1024 * sizeof(float));
        pipe.InitBuffer(bo, 64 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 1024);
        const uint32_t off[4] = {0, 128, 256, 384};
        for (int i = 0; i < 4; ++i) o.SetValue(i, off[i]);
        Gather(d, s, o, 0, (uint32_t)4);
        Emit(OUT, 26, d, 4, "Gather off{0,128,256,384}");
        break;
    }
    case 27: {  // ★ THE ONE WE ACTUALLY NEED: column 3 of a 16x16 matrix (stride 16)
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 256 * sizeof(float));
        pipe.InitBuffer(bo, 64 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 256);  // s[i*16+j] = i*16+j
        for (int i = 0; i < 16; ++i) o.SetValue(i, (uint32_t)(i * 16 + 3));
        Gather(d, s, o, 0, (uint32_t)16);
        Emit(OUT, 27, d, 16, "Gather 16x16 col3");
        break;
    }
    case 28: {  // ★ 32x32 matrix, column 5 (stride 32)
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 1024 * sizeof(float));
        pipe.InitBuffer(bo, 64 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 1024);
        for (int i = 0; i < 32; ++i) o.SetValue(i, (uint32_t)(i * 32 + 5));
        Gather(d, s, o, 0, (uint32_t)32);
        Emit(OUT, 28, d, 32, "Gather 32x32 col5");
        break;
    }
    case 29: {  // byte-vs-element at a value only reachable under the element hypothesis
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 2048 * sizeof(float));
        pipe.InitBuffer(bo, 64 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 2048);
        const uint32_t off[4] = {1020, 1024, 2044, 2047};
        for (int i = 0; i < 4; ++i) o.SetValue(i, off[i]);
        Gather(d, s, o, 0, (uint32_t)4);
        Emit(OUT, 29, d, 4, "Gather off{1020,1024,2044,2047}");
        break;
    }

    // ---- 下列 test 30-32 是按「srcOffset 单位为 BYTE」写的（由 test 20-26 反推）----
    case 30: {  // ★ 16x16 矩阵取第 3 列（stride 16 元素 = 64 字节），byte 偏移
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 256 * sizeof(float));
        pipe.InitBuffer(bo, 64 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 256);
        for (int i = 0; i < 16; ++i) o.SetValue(i, (uint32_t)((i * 16 + 3) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)16);
        Emit(OUT, 30, d, 16, "Gather 16x16 col3 (byte off)");
        break;
    }
    case 31: {  // ★ 32x32 矩阵取第 5 列，byte 偏移
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 1024 * sizeof(float));
        pipe.InitBuffer(bo, 64 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 1024);
        for (int i = 0; i < 32; ++i) o.SetValue(i, (uint32_t)((i * 32 + 5) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)32);
        Emit(OUT, 31, d, 32, "Gather 32x32 col5 (byte off)");
        break;
    }
    case 32: {  // ★ 64x64 矩阵取第 7 列（我们真正需要的「跨步取列」形态）
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 4096 * sizeof(float));
        pipe.InitBuffer(bo, 128 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 128 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 4096);
        const uint32_t n = 64;
        for (uint32_t i = 0; i < n; ++i) o.SetValue(i, (i * 64 + 7) * (uint32_t)sizeof(float));
        Gather(d, s, o, 0, n);
        Emit(OUT, 32, d, 32, "Gather 64x64 col7 (byte off)");
        break;
    }
    case 33: {  // 行 gather：16x16 取第 9 行（连续 16 元素）—— 对照「连续」形态
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 256 * sizeof(float));
        pipe.InitBuffer(bo, 64 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 256);
        for (int j = 0; j < 16; ++j) o.SetValue(j, (uint32_t)((9 * 16 + j) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)16);
        Emit(OUT, 33, d, 16, "Gather 16x16 row9 (byte off)");
        break;
    }

    // ======================= Q3: count limits (need big UB) =======================
    case 46: {  // Muls at the UB ceiling for a 2-tensor op: 2*24576*4 = 196608 == UB limit
        TBuf<TPosition::VECCALC> bx, bd;
        pipe.InitBuffer(bx, 24576 * sizeof(float));
        pipe.InitBuffer(bd, 24576 * sizeof(float));
        auto x = bx.Get<float>(), d = bd.Get<float>();
        Ramp(x, 24576);
        Muls(d, x, 2.0f, 24576);
        EmitSample(OUT, 46, d, 24576, "Muls n=24576");
        break;
    }
    case 52: {  // Gather count=16321, src=16321 floats（全尺寸 src）
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 16321 * sizeof(float));
        pipe.InitBuffer(bo, 16321 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 16321 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 16321);
        for (int i = 0; i < 16321; ++i) o.SetValue(i, (uint32_t)((16321 - 1 - i) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)16321);
        EmitSample(OUT, 52, d, 16321, "Gather n=16321 rev fullsrc");
        break;
    }
    case 53: {  // Gather count=16336, src=16336 floats（全尺寸 src）
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 16336 * sizeof(float));
        pipe.InitBuffer(bo, 16336 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 16336 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 16336);
        for (int i = 0; i < 16336; ++i) o.SetValue(i, (uint32_t)((16336 - 1 - i) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)16336);
        EmitSample(OUT, 53, d, 16336, "Gather n=16336 rev fullsrc");
        break;
    }
    case 60: {  // Gather count=16320, src=16320 floats（全尺寸 src）
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 16320 * sizeof(float));
        pipe.InitBuffer(bo, 16320 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 16320 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 16320);
        for (int i = 0; i < 16320; ++i) o.SetValue(i, (uint32_t)((16320 - 1 - i) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)16320);
        EmitSample(OUT, 60, d, 16320, "Gather n=16320 rev fullsrc");
        break;
    }
    case 61: {  // Gather count 16384（小 src 解耦 UB 容量）
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, SRCBIG * sizeof(float));
        pipe.InitBuffer(bo, 16384 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 16384 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, SRCBIG);
        for (int i = 0; i < 16384; ++i) o.SetValue(i, (uint32_t)((i % SRCBIG) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)16384);
        EmitGatherSummary(OUT, 61, d, 16384, SRCBIG, "Gather n=16384 (small src)");
        break;
    }
    case 62: {  // Gather count 16385（小 src 解耦 UB 容量）
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, SRCBIG * sizeof(float));
        pipe.InitBuffer(bo, 16385 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 16385 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, SRCBIG);
        for (int i = 0; i < 16385; ++i) o.SetValue(i, (uint32_t)((i % SRCBIG) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)16385);
        EmitGatherSummary(OUT, 62, d, 16385, SRCBIG, "Gather n=16385 (small src)");
        break;
    }
    case 63: {  // Gather count 16386（小 src 解耦 UB 容量）
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, SRCBIG * sizeof(float));
        pipe.InitBuffer(bo, 16386 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 16386 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, SRCBIG);
        for (int i = 0; i < 16386; ++i) o.SetValue(i, (uint32_t)((i % SRCBIG) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)16386);
        EmitGatherSummary(OUT, 63, d, 16386, SRCBIG, "Gather n=16386 (small src)");
        break;
    }
    case 64: {  // Gather count=24512（小 src 1072 floats，期望 d[i]=i%16）
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 1072 * sizeof(float));
        pipe.InitBuffer(bo, 24512 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 24512 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 1072);
        for (int i = 0; i < 24512; ++i) o.SetValue(i, (uint32_t)((i % 16) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)24512);
        EmitGatherSummary(OUT, 64, d, 24512, 16, "Gather n=24512 (repeatTime wraps)");
        break;
    }
    case 65: {  // Gather count=16640（小 src 96 floats，期望 d[i]=i%16）
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 96 * sizeof(float));
        pipe.InitBuffer(bo, 16640 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 16640 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 96);
        for (int i = 0; i < 16640; ++i) o.SetValue(i, (uint32_t)((i % 16) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)16640);
        EmitGatherSummary(OUT, 65, d, 16640, 16, "Gather n=16640 (repeatTime wraps)");
        break;
    }
    case 70: {  // SIZER: count=64, src 只有 2 个 float —— 故意触发 size 检查以读出"最低要多大"
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 2 * sizeof(float));
        pipe.InitBuffer(bo, 64 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 64 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        s.SetValue(0, 0.0f); s.SetValue(1, 1.0f);
        for (int i = 0; i < 64; ++i) o.SetValue(i, (uint32_t)((i % 2) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)64);
        EmitSample(OUT, 70, d, 64, "SIZER cnt=64");
        break;
    }
    case 71: {  // SIZER: count=128, src 只有 2 个 float —— 故意触发 size 检查以读出"最低要多大"
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 2 * sizeof(float));
        pipe.InitBuffer(bo, 128 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 128 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        s.SetValue(0, 0.0f); s.SetValue(1, 1.0f);
        for (int i = 0; i < 128; ++i) o.SetValue(i, (uint32_t)((i % 2) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)128);
        EmitSample(OUT, 71, d, 128, "SIZER cnt=128");
        break;
    }
    case 72: {  // SIZER: count=256, src 只有 2 个 float —— 故意触发 size 检查以读出"最低要多大"
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 2 * sizeof(float));
        pipe.InitBuffer(bo, 256 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 256 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        s.SetValue(0, 0.0f); s.SetValue(1, 1.0f);
        for (int i = 0; i < 256; ++i) o.SetValue(i, (uint32_t)((i % 2) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)256);
        EmitSample(OUT, 72, d, 256, "SIZER cnt=256");
        break;
    }
    case 73: {  // SIZER: count=1024, src 只有 2 个 float —— 故意触发 size 检查以读出"最低要多大"
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 2 * sizeof(float));
        pipe.InitBuffer(bo, 1024 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 1024 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        s.SetValue(0, 0.0f); s.SetValue(1, 1.0f);
        for (int i = 0; i < 1024; ++i) o.SetValue(i, (uint32_t)((i % 2) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)1024);
        EmitSample(OUT, 73, d, 1024, "SIZER cnt=1024");
        break;
    }
    case 74: {  // SIZER: count=4096, src 只有 2 个 float —— 故意触发 size 检查以读出"最低要多大"
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 2 * sizeof(float));
        pipe.InitBuffer(bo, 4096 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 4096 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        s.SetValue(0, 0.0f); s.SetValue(1, 1.0f);
        for (int i = 0; i < 4096; ++i) o.SetValue(i, (uint32_t)((i % 2) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)4096);
        EmitSample(OUT, 74, d, 4096, "SIZER cnt=4096");
        break;
    }
    case 75: {  // SIZER: count=8192, src 只有 2 个 float —— 故意触发 size 检查以读出"最低要多大"
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 2 * sizeof(float));
        pipe.InitBuffer(bo, 8192 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 8192 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        s.SetValue(0, 0.0f); s.SetValue(1, 1.0f);
        for (int i = 0; i < 8192; ++i) o.SetValue(i, (uint32_t)((i % 2) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)8192);
        EmitSample(OUT, 75, d, 8192, "SIZER cnt=8192");
        break;
    }
    case 76: {  // SIZER: count=16320, src 只有 2 个 float —— 故意触发 size 检查以读出"最低要多大"
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 2 * sizeof(float));
        pipe.InitBuffer(bo, 16320 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 16320 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        s.SetValue(0, 0.0f); s.SetValue(1, 1.0f);
        for (int i = 0; i < 16320; ++i) o.SetValue(i, (uint32_t)((i % 2) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)16320);
        EmitSample(OUT, 76, d, 16320, "SIZER cnt=16320");
        break;
    }
    case 77: {  // VERIFY 公式: 预测最低 src = count/2+224 = 736 bytes；本 case 给 736 bytes
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 184 * sizeof(float));
        pipe.InitBuffer(bo, 1024 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 1024 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 184);
        for (int i = 0; i < 1024; ++i) o.SetValue(i, (uint32_t)((i % 184) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)1024);
        EmitGatherSummary(OUT, 77, d, 1024, 184, "VERIFY count=1024 src=184floats(==req)");
        break;
    }
    case 78: {  // VERIFY 公式: 预测最低 src = count/2+224 = 736 bytes；本 case 给 732 bytes
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 183 * sizeof(float));
        pipe.InitBuffer(bo, 1024 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 1024 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 183);
        for (int i = 0; i < 1024; ++i) o.SetValue(i, (uint32_t)((i % 183) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)1024);
        EmitGatherSummary(OUT, 78, d, 1024, 183, "VERIFY count=1024 src=183floats(<req)");
        break;
    }
    case 79: {  // 判定「正确区间是否 == src 元素个数」count=1024 src=600
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 600 * sizeof(float));
        pipe.InitBuffer(bo, 1024 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 1024 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 600);
        for (int i = 0; i < 1024; ++i) o.SetValue(i, (uint32_t)((i % 600) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)1024);
        EmitGatherSummary(OUT, 79, d, 1024, 600, "count=1024 src=600");
        break;
    }
    case 80: {  // 判定「正确区间是否 == src 元素个数」count=1024 src=300
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 300 * sizeof(float));
        pipe.InitBuffer(bo, 1024 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 1024 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 300);
        for (int i = 0; i < 1024; ++i) o.SetValue(i, (uint32_t)((i % 300) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)1024);
        EmitGatherSummary(OUT, 80, d, 1024, 300, "count=1024 src=300");
        break;
    }
    case 81: {  // 判定「正确区间是否 == src 元素个数」count=256 src=256
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 256 * sizeof(float));
        pipe.InitBuffer(bo, 256 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 256 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 256);
        for (int i = 0; i < 256; ++i) o.SetValue(i, (uint32_t)((i % 256) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)256);
        EmitGatherSummary(OUT, 81, d, 256, 256, "count=256 src=256 identity");
        break;
    }
    case 82: {  // 判定「正确区间是否 == src 元素个数」count=256 src=512
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 512 * sizeof(float));
        pipe.InitBuffer(bo, 256 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 256 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 512);
        for (int i = 0; i < 256; ++i) o.SetValue(i, (uint32_t)((i % 512) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)256);
        EmitGatherSummary(OUT, 82, d, 256, 512, "count=256 src=512 first-half");
        break;
    }
    case 66: {  // ★ 判别 uint8 截断：count=16448 = 257*64 → repeatTime 截断为 1
        //   - 若按 uint8 截断：只写 64 个元素        -> first mismatch = 64
        //   - 若不截断        ：写满 16448 个元素     -> first mismatch = 4096 (== src 元素数)
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 4096 * sizeof(float));
        pipe.InitBuffer(bo, 16448 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 16448 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 4096);
        for (int i = 0; i < 16448; ++i) o.SetValue(i, (uint32_t)((i % 4096) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)16448);
        EmitGatherSummary(OUT, 66, d, 16448, 4096, "Gather n=16448 (=257*64)");
        break;
    }
    case 54: {  // Gather count 64 (exactly one repeat, no tail)
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 128 * sizeof(float));
        pipe.InitBuffer(bo, 64 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 128 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 128);
        for (int i = 0; i < 64; ++i) o.SetValue(i, (uint32_t)((63 - i) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)64);
        EmitSample(OUT, 54, d, 64, "Gather n=64 rev");
        break;
    }
    case 55: {  // Gather count 65 (one repeat + tail 1)
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 128 * sizeof(float));
        pipe.InitBuffer(bo, 128 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 128 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 128);
        for (int i = 0; i < 65; ++i) o.SetValue(i, (uint32_t)((64 - i) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)65);
        EmitSample(OUT, 55, d, 65, "Gather n=65 rev");
        break;
    }
    case 40: {  // Muls count 1024
        TBuf<TPosition::VECCALC> bx, bd;
        pipe.InitBuffer(bx, 1024 * sizeof(float));
        pipe.InitBuffer(bd, 1024 * sizeof(float));
        auto x = bx.Get<float>(), d = bd.Get<float>();
        Ramp(x, 1024);
        Muls(d, x, 2.0f, 1024);
        EmitSample(OUT, 40, d, 1024, "Muls n=1024");
        break;
    }
    case 41: {  // Muls count 4096
        TBuf<TPosition::VECCALC> bx, bd;
        pipe.InitBuffer(bx, 4096 * sizeof(float));
        pipe.InitBuffer(bd, 4096 * sizeof(float));
        auto x = bx.Get<float>(), d = bd.Get<float>();
        Ramp(x, 4096);
        Muls(d, x, 2.0f, 4096);
        EmitSample(OUT, 41, d, 4096, "Muls n=4096");
        break;
    }
    case 42: {  // Muls count 16320
        TBuf<TPosition::VECCALC> bx, bd;
        pipe.InitBuffer(bx, 16320 * sizeof(float));
        pipe.InitBuffer(bd, 16320 * sizeof(float));
        auto x = bx.Get<float>(), d = bd.Get<float>();
        Ramp(x, 16320);
        Muls(d, x, 2.0f, 16320);
        EmitSample(OUT, 42, d, 16320, "Muls n=16320");
        break;
    }
    case 43: {  // Muls count 16384
        TBuf<TPosition::VECCALC> bx, bd;
        pipe.InitBuffer(bx, 16384 * sizeof(float));
        pipe.InitBuffer(bd, 16384 * sizeof(float));
        auto x = bx.Get<float>(), d = bd.Get<float>();
        Ramp(x, 16384);
        Muls(d, x, 2.0f, 16384);
        EmitSample(OUT, 43, d, 16384, "Muls n=16384");
        break;
    }
    case 44: {  // Add count 16320
        TBuf<TPosition::VECCALC> bx, by, bd;
        pipe.InitBuffer(bx, 16320 * sizeof(float));
        pipe.InitBuffer(by, 16320 * sizeof(float));
        pipe.InitBuffer(bd, 16320 * sizeof(float));
        auto x = bx.Get<float>(), y = by.Get<float>(), d = bd.Get<float>();
        Ramp(x, 16320);
        Duplicate(y, 1.0f, 16320);
        Add(d, x, y, 16320);
        EmitSample(OUT, 44, d, 16320, "Add n=16320");
        break;
    }
    case 45: {  // Add count 16384
        TBuf<TPosition::VECCALC> bx, by, bd;
        pipe.InitBuffer(bx, 16384 * sizeof(float));
        pipe.InitBuffer(by, 16384 * sizeof(float));
        pipe.InitBuffer(bd, 16384 * sizeof(float));
        auto x = bx.Get<float>(), y = by.Get<float>(), d = bd.Get<float>();
        Ramp(x, 16384);
        Duplicate(y, 1.0f, 16384);
        Add(d, x, y, 16384);
        EmitSample(OUT, 45, d, 16384, "Add n=16384");
        break;
    }
    case 47: {  // Gather count 1024
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 1024 * sizeof(float));
        pipe.InitBuffer(bo, 1024 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 1024 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 1024);
        for (int i = 0; i < 1024; ++i) o.SetValue(i, (uint32_t)((1023 - i) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)1024);
        EmitSample(OUT, 47, d, 1024, "Gather n=1024 rev");
        break;
    }
    case 48: {  // Gather count 4096
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 4096 * sizeof(float));
        pipe.InitBuffer(bo, 4096 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 4096 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 4096);
        for (int i = 0; i < 4096; ++i) o.SetValue(i, (uint32_t)((4095 - i) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)4096);
        EmitSample(OUT, 48, d, 4096, "Gather n=4096 rev");
        break;
    }
    case 49: {  // Gather count 16320 == 255*64 (max uint8 repeatTime for fp32)
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 16320 * sizeof(float));
        pipe.InitBuffer(bo, 16320 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 16320 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 16320);
        for (int i = 0; i < 16320; ++i) o.SetValue(i, (uint32_t)((16319 - i) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)16320);
        EmitSample(OUT, 49, d, 16320, "Gather n=16320 rev");
        break;
    }
    case 50: {  // Gather count 16384 (== 128*128) : repeatTime would be 256 -> uint8 overflow
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 16384 * sizeof(float));
        pipe.InitBuffer(bo, 16384 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 16384 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 16384);
        for (int i = 0; i < 16384; ++i) o.SetValue(i, (uint32_t)((16383 - i) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)16384);
        EmitSample(OUT, 50, d, 16384, "Gather n=16384 rev");
        break;
    }
    case 51: {  // Gather count 16384 + 1
        TBuf<TPosition::VECCALC> bs, bo, bd;
        pipe.InitBuffer(bs, 16385 * sizeof(float));
        pipe.InitBuffer(bo, 16385 * sizeof(uint32_t));
        pipe.InitBuffer(bd, 16385 * sizeof(float));
        auto s = bs.Get<float>();
        auto o = bo.Get<uint32_t>();
        auto d = bd.Get<float>();
        Ramp(s, 16385);
        for (int i = 0; i < 16385; ++i) o.SetValue(i, (uint32_t)((16384 - i) * sizeof(float)));
        Gather(d, s, o, 0, (uint32_t)16385);
        EmitSample(OUT, 51, d, 16385, "Gather n=16385 rev");
        break;
    }
    default:
        printf("[kernel] unknown testId=%d\n", (int)testId);
        break;
    }
    }  // if ASCEND_IS_AIV
}
