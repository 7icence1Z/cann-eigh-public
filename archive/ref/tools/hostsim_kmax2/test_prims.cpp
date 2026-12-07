// ============================================================================
// [w490] hostsim 新原语单测执行器（Brcb / Gather / Transpose / TransDataTo5HD）
//
// 本文件**只**调用 tools/hostsim/kernel_operator.h 里的替身实现；真值完全由
// test_prims.py 用 numpy 独立算出（逐 bit 比较）。C++ 侧不做任何计算，只负责：
//   读输入 .bin → 调原语 → 写输出 .bin
//
// 用法（参数由 test_prims.py 生成）：
//   test_prims.exe brcb        <inF> <outF> <repeatTime> <blkStride> <repStride> <in.bin> <out.bin>
//   test_prims.exe gather      <srcF> <dstF> <count> <base> <src.bin> <idx.bin> <out.bin>
//   test_prims.exe td5hd       <nrows> <pad> <r0> <c0> <rep> <srcRep> <dstRep> <in.bin> <out.bin> <overload>
//   test_prims.exe transpose16 <in.bin> <out.bin>
//   test_prims.exe fail_<case> ...
//
// 所有 UB 缓冲都走 TPipe::InitBuffer + TBuf，因此 kernel_operator.h 的
// 「裸地址必须落在已登记 UB 区间内」检查（w490）是被真实覆盖的。
// ============================================================================
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "kernel_operator.h"

using namespace AscendC;

static std::vector<uint8_t> ReadFile(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (f == nullptr) { std::fprintf(stderr, "cannot open %s\n", path); std::exit(2); }
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> v((size_t)n);
    if (n > 0 && std::fread(v.data(), 1, (size_t)n, f) != (size_t)n) {
        std::fprintf(stderr, "short read %s\n", path); std::exit(2);
    }
    std::fclose(f);
    return v;
}

static void WriteFile(const char* path, const void* p, size_t bytes) {
    FILE* f = std::fopen(path, "wb");
    if (f == nullptr) { std::fprintf(stderr, "cannot write %s\n", path); std::exit(2); }
    if (bytes > 0) std::fwrite(p, 1, bytes, f);
    std::fclose(f);
}

// ============================================================================
// [w490] PRIMER.md 里的三段代码**逐字**放这里，供「可复制粘贴」的正确性背书：
// 只要本文件编得过 + 单测过，手册里的片段就是改个函数名就能塞进 kernel 的。
// ============================================================================

// 片段 1：fp32 n×n 转置（n ≤ 64）
//   前提：src 至少 R 行 × srcStride 列、dst 至少 R 行 × R 列，
//        R = ((n+15)/16)*16、srcStride = 8*((n+7)/8)；两块起点都 32B（8 个 float）对齐。
//   形状（与官方 cheevj_her2k.hpp::Transpose64 同形）：方形 R×R tile、repeat = R/8、
//        dstRepStride = R、srcRepStride = 1。**16 个目的地址恒互不相同** —— 这是真机硬约束：
//        w490-t1 曾把"最右那组 16 列装不下时越界的那半块"指到同一块废块，同一条指令里
//        8 个 dst 地址重复，本地仿真全绿、真机 n=50 直接 RE。**不要用废块，把 tile 放宽到 R。**
//   注意：srcStride < R 时最后一个 repeat 会多读源行尾 8 个 float（落到源缓冲末尾的 slack 上），
//        所以源缓冲请按「R 行 × srcStride + 8 个 float」申请，或干脆把源也按 R 列留宽。
__aicore__ inline void PrimerTranspose(const LocalTensor<float>& dst, const LocalTensor<float>& src,
                                       int32_t n, int32_t srcStride) {
    const int32_t r   = ((n + 15) / 16) * 16;         // tile 边长 R（= dst 的行 stride）
    const int32_t rep = r / 8;                        // 覆盖源的 R 列（8 的倍数，恒为偶数）
    for (int32_t rg = 0; rg * 16 < r; ++rg) {
        const int32_t r0 = rg * 16;                   // 源列号 / 目标列号起点
        uint64_t srcList[NCHW_CONV_ADDR_LIST_SIZE];
        uint64_t dstList[NCHW_CONV_ADDR_LIST_SIZE];
        for (int32_t i = 0; i < 16; ++i) {
            srcList[i] = (uint64_t)src[(r0 + i) * srcStride].GetPhyAddr();   // 第 r0+i 行行首
        }
        for (int32_t k = 0; k < 8; ++k) {
            dstList[2 * k]     = (uint64_t)dst[k * r + r0].GetPhyAddr();
            dstList[2 * k + 1] = (uint64_t)dst[k * r + r0 + 8].GetPhyAddr();
        }
        const TransDataTo5HDParams p(false, false, (uint8_t)rep, (uint16_t)r, (uint16_t)1);
        TransDataTo5HD<float>(dstList, srcList, p);
        AscendC::PipeBarrier<PIPE_V>();
    }
}

// 片段 2：把长度 m 的向量 v 铺成 m×L 的「每行常数」矩阵 M（行 stride = L）
//   前提：L % 8 == 0、m % 8 == 0；v 至少 m 个元素；M 至少 m*L 个元素。
__aicore__ inline void PrimerBroadcastRows(const LocalTensor<float>& M, const LocalTensor<float>& v,
                                           int32_t m, int32_t L) {
    // 一次 vbrcb：8 个 v 元素 → 8 个 DataBlock，块步长 = L/8（= 下一行的同一个 8 列块），
    // 重复步长 = L 个 DataBlock（= 8 行）。
    const BrcbRepeatParams p((uint16_t)(L / 8), (uint16_t)L);
    for (int32_t cb = 0; cb < L / 8; ++cb) {          // 每次铺 8 列
        Brcb(M[cb * 8], v, (uint8_t)(m / 8), p);
    }
}

// 片段 3：按索引挑 n 个元素（例如列主元 / argmax 结果）：dst[i] = src[idx[i]]
//   前提：idxBytes[i] 是**字节**偏移（= 元素号 * sizeof(T)），n <= 64 时一条指令。
__aicore__ inline void PrimerGatherPick(const LocalTensor<float>& dst, const LocalTensor<float>& src,
                                        const LocalTensor<uint32_t>& idxBytes, int32_t n) {
    Gather(dst, src, idxBytes, 0, (uint32_t)n);
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "no op\n"); return 2; }
    const std::string op = argv[1];

    // ---------------------------------------------------------------- Brcb
    if (op == "brcb" && argc == 9) {
        const int inF = std::atoi(argv[2]);
        const int outF = std::atoi(argv[3]);
        const int rep = std::atoi(argv[4]);
        const int blkStride = std::atoi(argv[5]);
        const int repStride = std::atoi(argv[6]);
        std::vector<uint8_t> in = ReadFile(argv[7]);

        TPipe pipe;
        TBuf<TPosition::VECCALC> bSrc, bDst;
        pipe.InitBuffer(bSrc, (size_t)inF * sizeof(float));
        pipe.InitBuffer(bDst, (size_t)outF * sizeof(float));
        LocalTensor<float> src = bSrc.Get<float>();
        LocalTensor<float> dst = bDst.Get<float>();
        std::memcpy((void*)src.GetPhyAddr(), in.data(), in.size());
        for (int i = 0; i < outF; ++i) dst.GetPtr()[i] = 1.2345e30f;   // 哨兵：未写到的位置必须保留

        BrcbRepeatParams p((uint8_t)blkStride, (uint8_t)repStride);
        Brcb(dst, src, (uint8_t)rep, p);
        WriteFile(argv[8], (const void*)dst.GetPhyAddr(), (size_t)outF * sizeof(float));
        return 0;
    }

    // ---------------------------------------------------------------- Gather (count 形态)
    if (op == "gather" && argc == 9) {
        const int srcF = std::atoi(argv[2]);
        const int dstF = std::atoi(argv[3]);
        const uint32_t count = (uint32_t)std::atoi(argv[4]);
        const uint32_t base = (uint32_t)std::atoi(argv[5]);
        std::vector<uint8_t> sIn = ReadFile(argv[6]);
        std::vector<uint8_t> iIn = ReadFile(argv[7]);

        TPipe pipe;
        TBuf<TPosition::VECCALC> bSrc, bIdx, bDst;
        pipe.InitBuffer(bSrc, (size_t)srcF * sizeof(float));
        pipe.InitBuffer(bIdx, (size_t)(iIn.size() > 0 ? iIn.size() : 4));
        pipe.InitBuffer(bDst, (size_t)dstF * sizeof(float));
        LocalTensor<float> src = bSrc.Get<float>();
        LocalTensor<uint32_t> idx = bIdx.Get<uint32_t>();
        LocalTensor<float> dst = bDst.Get<float>();
        std::memcpy((void*)src.GetPhyAddr(), sIn.data(), sIn.size());
        std::memcpy((void*)idx.GetPhyAddr(), iIn.data(), iIn.size());
        for (int i = 0; i < dstF; ++i) dst.GetPtr()[i] = 1.2345e30f;

        Gather(dst, src, idx, base, count);
        WriteFile(argv[8], (const void*)dst.GetPhyAddr(), (size_t)dstF * sizeof(float));
        return 0;
    }

    // ---------------------------------------------------------------- TransDataTo5HD
    // 把 (nrows × pad) 的方阵缓冲按 16 行 × 8·rep 列的 tile 做转置，
    // src tile 起点 (r0,c0)，结果写进 dst 的 [c0+8r .. ][r0 ..] 区域。
    if (op == "td5hd" && (argc == 12 || argc == 13)) {
        const int nrows = std::atoi(argv[2]);
        const int pad = std::atoi(argv[3]);
        const int r0base = std::atoi(argv[4]);
        const int c0 = std::atoi(argv[5]);
        const int rep = std::atoi(argv[6]);
        const int srcRep = std::atoi(argv[7]);
        const int dstRep = std::atoi(argv[8]);
        const std::string overload = argv[11];
        const int rgCount = (argc == 13) ? std::atoi(argv[12]) : 1;   // 行组数（每组 16 行源）
        const int nF = nrows * pad;
        std::vector<uint8_t> in = ReadFile(argv[9]);

        TPipe pipe;
        TBuf<TPosition::VECCALC> bSrc, bDst;
        pipe.InitBuffer(bSrc, (size_t)nF * sizeof(float));
        pipe.InitBuffer(bDst, (size_t)nF * sizeof(float));
        LocalTensor<float> src = bSrc.Get<float>();
        LocalTensor<float> dst = bDst.Get<float>();
        std::memcpy((void*)src.GetPhyAddr(), in.data(), in.size());
        for (int i = 0; i < nF; ++i) dst.GetPtr()[i] = 1.2345e30f;

        for (int g = 0; g < rgCount; ++g) {
            const int r0 = r0base + g * 16;
            uint64_t srcList[NCHW_CONV_ADDR_LIST_SIZE];
            uint64_t dstList[NCHW_CONV_ADDR_LIST_SIZE];
            for (int32_t i = 0; i < NCHW_CONV_ADDR_LIST_SIZE; ++i)
                srcList[i] = (uint64_t)src[(r0 + i) * pad + c0].GetPhyAddr();
            for (int32_t k = 0; k < 8; ++k) {
                dstList[2 * k] = (uint64_t)dst[(c0 + k) * pad + r0].GetPhyAddr();
                dstList[2 * k + 1] = (uint64_t)dst[(c0 + k) * pad + r0 + 8].GetPhyAddr();
            }
            TransDataTo5HDParams params(false, false, (uint8_t)rep, (uint16_t)dstRep, (uint16_t)srcRep);

            if (overload == "raw") {
                TransDataTo5HD<float>(dstList, srcList, params);
            } else if (overload == "tensor") {
                // uint64_t 张量形态：把地址表放进 UB 再传
                TBuf<TPosition::VECCALC> bDl, bSl;
                pipe.InitBuffer(bDl, 16 * sizeof(uint64_t));
                pipe.InitBuffer(bSl, 16 * sizeof(uint64_t));
                LocalTensor<uint64_t> dl = bDl.Get<uint64_t>();
                LocalTensor<uint64_t> sl = bSl.Get<uint64_t>();
                for (int i = 0; i < 16; ++i) { dl.GetPtr()[i] = dstList[i]; sl.GetPtr()[i] = srcList[i]; }
                TransDataTo5HD<float>(dl, sl, params);
            } else {  // LocalTensor<T> 数组形态
                LocalTensor<float> dstArr[NCHW_CONV_ADDR_LIST_SIZE];
                LocalTensor<float> srcArr[NCHW_CONV_ADDR_LIST_SIZE];
                for (int i = 0; i < 16; ++i) {
                    dstArr[i] = dst[(c0 + i / 2) * pad + r0 + (i % 2) * 8];
                    srcArr[i] = src[(r0 + i) * pad + c0];
                }
                TransDataTo5HD<float>(dstArr, srcArr, params);
            }
        }
        WriteFile(argv[10], (const void*)dst.GetPhyAddr(), (size_t)nF * sizeof(float));
        return 0;
    }

    // ---------------------------------------------------------------- Transpose（16bit）
    if (op == "transpose16" && argc == 4) {
        std::vector<uint8_t> in = ReadFile(argv[2]);
        TPipe pipe;
        TBuf<TPosition::VECCALC> bSrc, bDst;
        pipe.InitBuffer(bSrc, 256 * sizeof(uint16_t));
        pipe.InitBuffer(bDst, 256 * sizeof(uint16_t));
        LocalTensor<uint16_t> src = bSrc.Get<uint16_t>();
        LocalTensor<uint16_t> dst = bDst.Get<uint16_t>();
        std::memcpy((void*)src.GetPhyAddr(), in.data(), in.size());
        for (int i = 0; i < 256; ++i) dst.GetPtr()[i] = 0xDEADu;
        Transpose(dst, src);
        WriteFile(argv[3], (const void*)dst.GetPhyAddr(), 256 * sizeof(uint16_t));
        return 0;
    }

    // ---------------------------------------------------------------- Gather（mask 形态）
    if (op == "gather_mask" && argc == 10) {
        const int srcF = std::atoi(argv[2]);
        const int dstF = std::atoi(argv[3]);
        const int rep = std::atoi(argv[4]);
        const int dstRep = std::atoi(argv[5]);
        const int nLane = std::atoi(argv[6]);
        const uint32_t base = (uint32_t)std::atoi(argv[7]);
        std::vector<uint8_t> sIn = ReadFile(argv[8]);
        std::vector<uint8_t> iIn = ReadFile(argv[9]);

        TPipe pipe;
        TBuf<TPosition::VECCALC> bSrc, bIdx, bDst;
        pipe.InitBuffer(bSrc, (size_t)srcF * sizeof(float));
        pipe.InitBuffer(bIdx, (size_t)iIn.size());
        pipe.InitBuffer(bDst, (size_t)dstF * sizeof(float));
        LocalTensor<float> src = bSrc.Get<float>();
        LocalTensor<uint32_t> idx = bIdx.Get<uint32_t>();
        LocalTensor<float> dst = bDst.Get<float>();
        std::memcpy((void*)src.GetPhyAddr(), sIn.data(), sIn.size());
        std::memcpy((void*)idx.GetPhyAddr(), iIn.data(), iIn.size());
        for (int i = 0; i < dstF; ++i) dst.GetPtr()[i] = 1.2345e30f;

        const uint64_t mask = (nLane >= 64) ? ~0ull : ((1ull << nLane) - 1ull);
        Gather(dst, src, idx, base, mask, (uint8_t)rep, (uint16_t)dstRep);
        WriteFile("g_out.bin", (const void*)dst.GetPhyAddr(), (size_t)dstF * sizeof(float));
        return 0;
    }

    // ---------------------------------------------------------------- 调用形态编译期兼容性
    // 真机上 kernel agent 会写的**每一种**调用写法都在这里出现一次：
    // 只要本文件编得过，同一份 kernel 源码的 API 用法就与真机一致（这是"仿替身"最容易跑偏的地方）。
    if (op == "api_forms") {
        TPipe pipe;
        TBuf<TPosition::VECCALC> a, b, c, d, e2, f;
        pipe.InitBuffer(a, 64 * 64 * sizeof(float));
        pipe.InitBuffer(b, 64 * 64 * sizeof(float));
        pipe.InitBuffer(c, 64 * 64 * sizeof(float));
        pipe.InitBuffer(d, 64 * sizeof(uint32_t));
        pipe.InitBuffer(e2, 2 * sizeof(uint64_t));
        pipe.InitBuffer(f, 2 * sizeof(uint64_t));
        LocalTensor<float> src = a.Get<float>();
        LocalTensor<float> dst = b.Get<float>();
        LocalTensor<float> tmp = c.Get<float>();
        LocalTensor<uint32_t> idx = d.Get<uint32_t>();
        for (int i = 0; i < 64; ++i) idx.GetPtr()[i] = (uint32_t)(i * 4);

        // Brcb：两种参数写法
        Brcb(dst, src, 4, {1, 8});
        Brcb(dst, src, 4, BrcbRepeatParams(1, 8));
        Brcb(dst, src, 4, BrcbRepeatParams());
        // TransDataTo5HD：三种重载（地址表 / uint64 张量 / LocalTensor 数组）
        uint64_t srcList[NCHW_CONV_ADDR_LIST_SIZE];
        uint64_t dstList[NCHW_CONV_ADDR_LIST_SIZE];
        for (int i = 0; i < 16; ++i) {
            srcList[i] = (uint64_t)src[i * 8].GetPhyAddr();
            dstList[i] = (uint64_t)dst[i * 8].GetPhyAddr();
        }
        LocalTensor<float> dstArr[NCHW_CONV_ADDR_LIST_SIZE];
        LocalTensor<float> srcArr[NCHW_CONV_ADDR_LIST_SIZE];
        for (int i = 0; i < 16; ++i) { dstArr[i] = dst[i * 8]; srcArr[i] = src[i * 8]; }
        TransDataTo5HD<float>(dstList, srcList, TransDataTo5HDParams());
        TransDataTo5HD<float>(dstList, srcList, TransDataTo5HDParams(false, false, 1, 0, 0));
        TransDataTo5HD<float>(dstArr, srcArr, TransDataTo5HDParams());
        LocalTensor<uint64_t> dl = e2.Get<uint64_t>();
        LocalTensor<uint64_t> sl = f.Get<uint64_t>();
        for (int i = 0; i < 2; ++i) { dl.GetPtr()[i] = 0; sl.GetPtr()[i] = 0; }
        // Gather：count 形态 + mask 形态（uint64 与 mask[]）
        Gather(dst, src, idx, 0, 8);
        Gather(dst, src, idx, 0, 0xful, 1, 8);
        uint64_t maskArr[2] = {0xful, 0ull};
        Gather(dst, src, idx, 0, maskArr, 1, 8);
        // Transpose：16bit 形态
        TBuf<TPosition::VECCALC> g, h;
        pipe.InitBuffer(g, 256 * sizeof(uint16_t));
        pipe.InitBuffer(h, 256 * sizeof(uint16_t));
        LocalTensor<uint16_t> hs = g.Get<uint16_t>();
        LocalTensor<uint16_t> hd = h.Get<uint16_t>();
        Transpose(hd, hs);
        // GetPhyAddr 是官方构造地址表的手段
        (void)src.GetPhyAddr();
        (void)src[(int64_t)0].GetPhyAddr();
        std::printf("API_FORMS_OK\n");
        return 0;
    }

    // ---------------------------------------------------------------- PRIMER 片段（逐字编译验证）
    // primer transpose <n> <srcStride> <rows> <in.bin> <out.bin>
    //                  src: rows*srcStride(+8 slack)  dst: rows*rows（rows 必须 = ((n+15)/16)*16）
    // primer brcb      <m> <L> <in.bin(v)> <out.bin(M)>
    // primer gather    <n> <in.bin(base)> <idx.bin> <out.bin>
    if (op == "primer" && argc >= 4) {
        const std::string what = argv[2];
        if (what == "transpose" && argc == 8) {
            const int n = std::atoi(argv[3]);
            const int srcStride = std::atoi(argv[4]);
            const int rows = std::atoi(argv[5]);
            const int r = ((n + 15) / 16) * 16;
            if (rows != r) {
                std::fprintf(stderr, "rows 必须是 ((n+15)/16)*16 = %d\n", r);
                return 2;
            }
            std::vector<uint8_t> in = ReadFile(argv[6]);
            TPipe pipe;
            TBuf<TPosition::VECCALC> bS, bD;
            // 源缓冲多给 8 个 float：srcStride < R 时最后一个 repeat 会多读源行尾 8 个 float
            pipe.InitBuffer(bS, (size_t)(rows * srcStride + 8) * sizeof(float));
            pipe.InitBuffer(bD, (size_t)rows * rows * sizeof(float));
            LocalTensor<float> src = bS.Get<float>();
            LocalTensor<float> dst = bD.Get<float>();
            std::memcpy((void*)src.GetPhyAddr(), in.data(), in.size());
            for (int i = 0; i < rows * rows; ++i) dst.GetPtr()[i] = 1.2345e30f;
            PrimerTranspose(dst, src, n, srcStride);
            WriteFile(argv[7], (const void*)dst.GetPhyAddr(), (size_t)rows * rows * sizeof(float));
            return 0;
        }
        if (what == "brcb" && argc == 7) {
            const int m = std::atoi(argv[3]);
            const int L = std::atoi(argv[4]);
            std::vector<uint8_t> in = ReadFile(argv[5]);
            TPipe pipe;
            TBuf<TPosition::VECCALC> bV, bM;
            pipe.InitBuffer(bV, (size_t)m * sizeof(float));
            pipe.InitBuffer(bM, (size_t)m * L * sizeof(float));
            LocalTensor<float> v = bV.Get<float>();
            LocalTensor<float> M = bM.Get<float>();
            std::memcpy((void*)v.GetPhyAddr(), in.data(), in.size());
            for (int i = 0; i < m * L; ++i) M.GetPtr()[i] = 1.2345e30f;
            PrimerBroadcastRows(M, v, m, L);
            WriteFile(argv[6], (const void*)M.GetPhyAddr(), (size_t)m * L * sizeof(float));
            return 0;
        }
        if (what == "gather" && argc == 7) {
            const int n = std::atoi(argv[3]);
            std::vector<uint8_t> in = ReadFile(argv[4]);
            std::vector<uint8_t> idxIn = ReadFile(argv[5]);
            TPipe pipe;
            TBuf<TPosition::VECCALC> bS, bI, bD;
            pipe.InitBuffer(bS, in.size());
            pipe.InitBuffer(bI, idxIn.size());
            pipe.InitBuffer(bD, (size_t)n * sizeof(float));
            LocalTensor<float> src = bS.Get<float>();
            LocalTensor<uint32_t> idx = bI.Get<uint32_t>();
            LocalTensor<float> dst = bD.Get<float>();
            std::memcpy((void*)src.GetPhyAddr(), in.data(), in.size());
            std::memcpy((void*)idx.GetPhyAddr(), idxIn.data(), idxIn.size());
            for (int i = 0; i < n; ++i) dst.GetPtr()[i] = 1.2345e30f;
            PrimerGatherPick(dst, src, idx, n);
            WriteFile(argv[6], (const void*)dst.GetPhyAddr(), (size_t)n * sizeof(float));
            return 0;
        }
        std::fprintf(stderr, "bad primer args\n");
        return 2;
    }

    // ---------------------------------------------------------------- 失败路径（必须 abort）
    if (op == "fail_gather_mask_nonprefix") {
        TPipe pipe;
        TBuf<TPosition::VECCALC> a, b, c;
        pipe.InitBuffer(a, 64 * sizeof(float));
        pipe.InitBuffer(b, 64 * sizeof(float));
        pipe.InitBuffer(c, 64 * sizeof(uint32_t));
        LocalTensor<float> src = a.Get<float>();
        LocalTensor<float> dst = b.Get<float>();
        LocalTensor<uint32_t> idx = c.Get<uint32_t>();
        for (int i = 0; i < 64; ++i) { idx.GetPtr()[i] = (uint32_t)(i * 4); }
        Gather(dst, src, idx, 0, 0x5ull, 1, 8);      // 非前缀掩码 ⇒ 必须 abort
        std::printf("NO_ABORT\n");
        return 0;
    }
    if (op == "fail_transpose_f32") {
        TPipe pipe;
        TBuf<TPosition::VECCALC> a, b;
        pipe.InitBuffer(a, 256 * sizeof(float));
        pipe.InitBuffer(b, 256 * sizeof(float));
        LocalTensor<float> s = a.Get<float>();
        LocalTensor<float> d = b.Get<float>();
        Transpose(d, s);                    // fp32 ⇒ 真机不支持，hostsim 必须 abort
        std::printf("NO_ABORT\n");
        return 0;
    }
    if (op == "fail_td5hd_misalign" || op == "fail_td5hd_oob") {
        TPipe pipe;
        TBuf<TPosition::VECCALC> a, b;
        pipe.InitBuffer(a, 64 * 64 * sizeof(float));
        pipe.InitBuffer(b, 64 * 64 * sizeof(float));
        LocalTensor<float> src = a.Get<float>();
        LocalTensor<float> dst = b.Get<float>();
        uint64_t srcList[NCHW_CONV_ADDR_LIST_SIZE];
        uint64_t dstList[NCHW_CONV_ADDR_LIST_SIZE];
        for (int i = 0; i < 16; ++i) {
            srcList[i] = (uint64_t)src[i * 64].GetPhyAddr();
            dstList[i] = (uint64_t)dst[(i / 2) * 64 + (i % 2) * 8].GetPhyAddr();
        }
        if (op == "fail_td5hd_misalign") srcList[3] += 4;              // 非 32B 对齐
        else srcList[15] = (uint64_t)src.GetPhyAddr() + 64 * 64 * 4 - 16;  // 尾部放不下 32B
        TransDataTo5HDParams params(false, false, 1, 0, 0);
        TransDataTo5HD<float>(dstList, srcList, params);
        std::printf("NO_ABORT\n");
        return 0;
    }
    if (op == "fail_td5hd_dup_dst") {
        // [w490b] 真机实测：同一条指令内 16 个目的地址必须互不相同，
        //   重复目的地址（例如"越界半块全丢进同一块废块"）真机会 RE。
        TPipe pipe;
        TBuf<TPosition::VECCALC> a, b;
        pipe.InitBuffer(a, 64 * 64 * sizeof(float));
        pipe.InitBuffer(b, 64 * 64 * sizeof(float));
        LocalTensor<float> src = a.Get<float>();
        LocalTensor<float> dst = b.Get<float>();
        uint64_t srcList[NCHW_CONV_ADDR_LIST_SIZE];
        uint64_t dstList[NCHW_CONV_ADDR_LIST_SIZE];
        for (int i = 0; i < 16; ++i) {
            srcList[i] = (uint64_t)src[i * 64].GetPhyAddr();
            dstList[i] = (uint64_t)dst[(i / 2) * 64 + (i % 2) * 8].GetPhyAddr();
        }
        dstList[7] = dstList[1];                          // 故意让两个目的地址相同
        TransDataTo5HDParams params(false, false, 1, 0, 0);
        TransDataTo5HD<float>(dstList, srcList, params);
        std::printf("NO_ABORT\n");
        return 0;
    }
    if (op == "fail_gather_oob") {
        TPipe pipe;
        TBuf<TPosition::VECCALC> a, b, c;
        pipe.InitBuffer(a, 64 * sizeof(float));
        pipe.InitBuffer(b, 64 * sizeof(float));
        pipe.InitBuffer(c, 8 * sizeof(uint32_t));
        LocalTensor<float> src = a.Get<float>();
        LocalTensor<float> dst = b.Get<float>();
        LocalTensor<uint32_t> idx = c.Get<uint32_t>();
        for (int i = 0; i < 8; ++i) idx.GetPtr()[i] = (uint32_t)(i * 4);
        idx.GetPtr()[7] = 1024;                                  // 远超 src 的 256B
        Gather(dst, src, idx, 0, 8);
        std::printf("NO_ABORT\n");
        return 0;
    }

    std::fprintf(stderr, "bad args (op=%s argc=%d)\n", op.c_str(), argc);
    return 2;
}
