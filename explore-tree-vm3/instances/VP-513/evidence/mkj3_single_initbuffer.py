#!/usr/bin/env python3
"""VP-513 J3: 把变体的 8 次 pipe.InitBuffer 合并为**一次** InitBuffer + 手工段偏移。

改写范围仅限 LstsqMain 的 UB buffer 分配段：
  - 8 个 TBuf（tRow/tT/tCol/tC/tV/tX/tSol/tS）-> 1 个 tAll
  - 每段字节数 = V228 对应 InitBuffer 的实参（元素数*4 + 32），偏移按段累加（全在 32B 上）
  - 每个 LocalTensor 用 TBuf::GetWithOffset<float>(元素数+8, 段偏移)，元素数与原 Get<float>() 相同
  - 数值语句一行不动（它们只读 LocalTensor 内容，与基址无关）

运行前会断言锚点唯一；任何断言失败即中止（不改文件）。
"""
import sys

DST = "/home/wzh/go/cannjudge/lstsq/work/W23-V513-flat/code/op_kernel/linalg_lstsq.cpp"
s = open(DST, encoding="utf-8").read()

OLD = """        const uint32_t R = 8u;
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> tRow, tT, tCol, tC, tV, tX, tSol;
        // W17-V76: 列 inf-范数 s_j（QR 前缩放用，回代反缩放用；n<=256）
        AscendC::TBuf<AscendC::TPosition::VECCALC> tS;
        // tRow 有两个用途：A 转置的 8 行块（8*n 元素）与 B 转置的 8 行块（8*k 元素）。
        // 原按 8*n 分配，k > n+1 时 B 转置块（8*k）会越过该 buffer。
        const uint32_t rowForA = (R * mN + 7u) & ~7u;
        const uint32_t rowForB = alignUp8(R) * mK;
        const uint32_t rowAlloc = (rowForA > rowForB) ? rowForA : rowForB;
        pipe.InitBuffer(tRow, rowAlloc * (uint32_t)sizeof(float) + 32u);
        // tT 与 tRow 同构：A 转置写 8*n 元素，B 转置写 8*k 元素（c*Rt+r 的上界）。
        const uint32_t tForA = alignUp8(R) * mN;
        const uint32_t tForB = alignUp8(R) * mK;
        const uint32_t tAlloc = (tForA > tForB) ? tForA : tForB;
        pipe.InitBuffer(tT, tAlloc * (uint32_t)sizeof(float) + 32u);
        pipe.InitBuffer(tCol, mMp * (uint32_t)sizeof(float) + 32u);
        pipe.InitBuffer(tC, mMp * (uint32_t)sizeof(float) + 32u);
        pipe.InitBuffer(tV, mMp * (uint32_t)sizeof(float) + 32u);
        pipe.InitBuffer(tX, mMp * (uint32_t)sizeof(float) + 32u);
        pipe.InitBuffer(tSol, (mN * mK + 7u) / 8u * 32u + 32u);
        pipe.InitBuffer(tS, ((mN + 7u) & ~7u) * (uint32_t)sizeof(float) + 32u);
        AscendC::LocalTensor<float> ubRow = tRow.Get<float>();
        AscendC::LocalTensor<float> ubT = tT.Get<float>();
        AscendC::LocalTensor<float> ubCol = tCol.Get<float>();
        AscendC::LocalTensor<float> ubC = tC.Get<float>();
        AscendC::LocalTensor<float> ubV = tV.Get<float>();
        AscendC::LocalTensor<float> ubX = tX.Get<float>();
        AscendC::LocalTensor<float> ubSol = tSol.Get<float>();
        AscendC::LocalTensor<float> ubS = tS.Get<float>();
"""

NEW = """        const uint32_t R = 8u;
        // ★v23-V513（J3）：单次 InitBuffer / 静态 Tensor。
        //   V228 是 8 次 pipe.InitBuffer（tRow/tT/tCol/tC/tV/tX/tSol/tS）；
        //   这里合并成**一次** InitBuffer + 手工段偏移：每段字节数与原 InitBuffer 实参逐段相同
        //   （元素数*4 + 32），段边界全落在 32B 上 ⇒ 各 LocalTensor 的对齐与长度语义不变。
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> tAll;
        // tRow 有两个用途：A 转置的 8 行块（8*n 元素）与 B 转置的 8 行块（8*k 元素）。
        // 原按 8*n 分配，k > n+1 时 B 转置块（8*k）会越过该 buffer。
        const uint32_t rowForA = (R * mN + 7u) & ~7u;
        const uint32_t rowForB = alignUp8(R) * mK;
        const uint32_t rowAlloc = (rowForA > rowForB) ? rowForA : rowForB;
        // tT 与 tRow 同构：A 转置写 8*n 元素，B 转置写 8*k 元素（c*Rt+r 的上界）。
        const uint32_t tForA = alignUp8(R) * mN;
        const uint32_t tForB = alignUp8(R) * mK;
        const uint32_t tAlloc = (tForA > tForB) ? tForA : tForB;
        // 每段字节数 = V228 对应 InitBuffer 的第二个实参
        const uint32_t segRow = rowAlloc * (uint32_t)sizeof(float) + 32u;
        const uint32_t segT   = tAlloc   * (uint32_t)sizeof(float) + 32u;
        const uint32_t segCol = mMp      * (uint32_t)sizeof(float) + 32u;
        const uint32_t segSol = (mN * mK + 7u) / 8u * 32u + 32u;
        const uint32_t segS   = ((mN + 7u) & ~7u) * (uint32_t)sizeof(float) + 32u;
        const uint32_t offRow = 0;
        const uint32_t offT   = offRow + segRow;
        const uint32_t offCol = offT   + segT;
        const uint32_t offC   = offCol + segCol;
        const uint32_t offV   = offC   + segCol;
        const uint32_t offX   = offV   + segCol;
        const uint32_t offSol = offX   + segCol;
        const uint32_t offS   = offSol + segSol;
        pipe.InitBuffer(tAll, offS + segS);
        // 元素数取 V228 的 Get<float>() 值（bufLen/sizeof(float) = 元素数 + 8）
        AscendC::LocalTensor<float> ubRow = tAll.GetWithOffset<float>(rowAlloc + 8u, offRow);
        AscendC::LocalTensor<float> ubT   = tAll.GetWithOffset<float>(tAlloc + 8u, offT);
        AscendC::LocalTensor<float> ubCol = tAll.GetWithOffset<float>(mMp + 8u, offCol);
        AscendC::LocalTensor<float> ubC   = tAll.GetWithOffset<float>(mMp + 8u, offC);
        AscendC::LocalTensor<float> ubV   = tAll.GetWithOffset<float>(mMp + 8u, offV);
        AscendC::LocalTensor<float> ubX   = tAll.GetWithOffset<float>(mMp + 8u, offX);
        AscendC::LocalTensor<float> ubSol = tAll.GetWithOffset<float>((mN * mK + 7u) / 8u * 8u + 8u, offSol);
        // W17-V76: 列 inf-范数 s_j（QR 前缩放用，回代反缩放用；n<=256）
        AscendC::LocalTensor<float> ubS   = tAll.GetWithOffset<float>(((mN + 7u) & ~7u) + 8u, offS);
"""

if "--revert" in sys.argv:
    n = s.count(NEW)
    assert n == 1, f"NEW anchor count={n}"
    s = s.replace(NEW, OLD)
    open(DST, "w", encoding="utf-8").write(s)
    print("reverted J3 ->", DST)
    sys.exit(0)

assert s.count(OLD) == 1, f"OLD anchor count={s.count(OLD)}"
s = s.replace(OLD, NEW)
open(DST, "w", encoding="utf-8").write(s)
print("patched J3 ->", DST)
