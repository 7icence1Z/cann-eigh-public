# -*- coding: utf-8 -*-
"""在 var_base (= pkgB1, md5 b86cd8eb...) 的副本上实施 W571y_SYNC_VEC_IMPL.md §5.1
的「阶段 A」（cf 站点矢量化 + tLane 基础设施）。A-1..A-13 逐条落地。

只做**字面量替换**，每条替换都断言「恰好命中 1 次」，任何一条没命中就整体放弃、
不写文件 —— 避免在错误的行号上动刀。
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "var_base" / "linalg_eigh.cpp"
DSTDIR = HERE / "var_pA"


def md5b(b):
    return hashlib.md5(b).hexdigest()


# (编号, 说明, old, new)
PATCHES = []


def P(num, note, old, new):
    PATCHES.append((num, note, old, new))


# ---- A-1：新增 tLane 缓冲声明
P("A-1", "TBuf 声明追加 tLane",
  "    TBuf<TPosition::VECCALC> tA, tQ, tw, tM1, tI, tQb, tSz, tSv, tSec, tSm;\n",
  "    TBuf<TPosition::VECCALC> tA, tQ, tw, tM1, tI, tQb, tSz, tSv, tSec, tSm, tLane;\n")

# ---- A-2：InitBuffer
P("A-2", "InitBuffer(tLane, 1408 float = 5632 B)",
  "    pipe.InitBuffer(tSm, smFloats * sizeof(float));\n",
  "    pipe.InitBuffer(tSm, smFloats * sizeof(float));\n"
  "    constexpr int64_t laneFloats = 1408;   // §4.2：1408 float = 5632 B\n"
  "    pipe.InitBuffer(tLane, laneFloats * sizeof(float));\n")

# ---- A-3：Lane / LaneU 视图
P("A-3", "Lane / LaneU 视图",
  "    LocalTensor<uint32_t> SmU = tSm.Get<uint32_t>();\n",
  "    LocalTensor<uint32_t> SmU = tSm.Get<uint32_t>();\n"
  "    LocalTensor<float>    Lane  = tLane.Get<float>();\n"
  "    LocalTensor<uint32_t> LaneU = tLane.Get<uint32_t>();\n")

# ---- A-6：把 laneFloats 计入 UB 预算守卫
P("A-6", "UB 预算守卫 + 1408 float",
  "szFloats + svFloats + secFloats + smFloats) * 4 + iFloats * 4) > (int64_t)EIGH_UB_USABLE) {\n",
  "szFloats + svFloats + secFloats + smFloats + 1408) * 4 + iFloats * 4) > (int64_t)EIGH_UB_USABLE) {\n")

# ---- A-4：M1DALineSolve 签名
P("A-4", "M1DALineSolve 追加 Lane/LaneU 形参",
  "__aicore__ inline void M1DALineSolve(LocalTensor<float>& Sm, LocalTensor<uint32_t>& SmU,\n"
  "                                     LocalTensor<float>& Q,\n",
  "__aicore__ inline void M1DALineSolve(LocalTensor<float>& Sm, LocalTensor<uint32_t>& SmU,\n"
  "                                     LocalTensor<float>& Lane,\n"
  "                                     LocalTensor<uint32_t>& LaneU,\n"
  "                                     LocalTensor<float>& Q,\n")

# ---- A-5：调用点实参
P("A-5", "调用点追加 Lane, LaneU",
  "    M1DALineSolve(Sm, SmU, Q, W, gA, gV, n, uplo);\n",
  "    M1DALineSolve(Sm, SmU, Lane, LaneU, Q, W, gA, gV, n, uplo);\n")

# ---- 槽位表（§2 通用约定，L = 0，因为 Lane = tLane.Get<float>() 从 0 起）
P("S-1", "Lane 槽位表（§2 通用约定）",
  "    const int64_t TAB = PAY + yw * rbSpan;\n",
  "    const int64_t TAB = PAY + yw * rbSpan;\n"
  "\n"
  "    // ---- [阶段A] §2 通用约定：tLane 槽位表（L = 0）\n"
  "    const int64_t L     = 0;\n"
  "    const int64_t sY    = L +  0;    const int64_t sQ    = L +  64;\n"
  "    const int64_t sXn   = L + 128;   const int64_t sTn   = L + 192;\n"
  "    const int64_t sSg   = L + 256;   const int64_t sBeta = L + 320;\n"
  "    const int64_t sLead = L + 384;   const int64_t sDen  = L + 448;\n"
  "    const int64_t sTau  = L + 512;   const int64_t sTauS = L + 576;\n"
  "    const int64_t sCfS  = L + 640;   const int64_t sScr  = L + 704;\n"
  "    const int64_t sBC   = L + 768;   const int64_t sZT   = L + 832;\n"
  "    const int64_t sMK   = L + 896;   const int64_t sOne  = L + 960;\n"
  "    const int64_t sDS   = L + 1024;  const int64_t sES   = L + 1088;\n"
  "    const int64_t sTS   = L + 1152;  const int64_t sX0S  = L + 1216;\n"
  "    const int64_t sXnS  = L + 1280;\n")

# ---- A-7：每矩阵初始化（for 之前）
P("A-7", "每矩阵初始化 sOne / sZT",
  "    for (int64_t k = 0; k + 2 < n; ++k) {\n"
  "\n"
  "        AscendC::Mul(Sm[T1], Sm[tA + k * pad], Sm[tA + k * pad], np);\n",
  "    // ---- [阶段A] 每矩阵初始化（不在循环里）\n"
  "    AscendC::Duplicate(Lane[sOne], 1.0f, 64u);\n"
  "    AscendC::Duplicate(LaneU[sZT], static_cast<uint32_t>(0), np);\n"
  "\n"
  "    for (int64_t k = 0; k + 2 < n; ++k) {\n"
  "\n"
  "        AscendC::Mul(Sm[T1], Sm[tA + k * pad], Sm[tA + k * pad], np);\n")

# ---- A-8：tauU -> Lane（借 :3925-3926 已有的 S_V，必须放在它之后）
P("A-8", "tauU/tauS 落到 Lane",
  "        AscendC::Duplicate(Sm[tA + k * pad], 0.0f, static_cast<uint32_t>(k + 1));\n"
  "        Sm.SetValue(tA + k * pad + k + 1, lead);\n"
  "        SetFlag<HardEvent::S_V>(evS);\n"
  "        WaitFlag<HardEvent::S_V>(evS);\n",
  "        AscendC::Duplicate(Sm[tA + k * pad], 0.0f, static_cast<uint32_t>(k + 1));\n"
  "        Sm.SetValue(tA + k * pad + k + 1, lead);\n"
  "        SetFlag<HardEvent::S_V>(evS);\n"
  "        WaitFlag<HardEvent::S_V>(evS);\n"
  "        // ---- [阶段A] tauU -> Lane（复用上面已有的 S_V，不新增同步）\n"
  "        AscendC::Duplicate(Lane[sTau], tauU, 1u);\n"
  "        AscendC::Muls(Lane[sTauS], Lane[sTau], -1.0f, 1u);\n")

# ---- A-9/A-10/A-11/A-12/A-13：cf 站点整体改写
P("A-9..A-13", "cf 站点矢量化（删 SYNC-3，Gather 广播 + Mul/MulAddDst）",
  "        SetFlag<HardEvent::V_S>(evS);\n"
  "        WaitFlag<HardEvent::V_S>(evS);\n"
  "        const float cf = -0.5f * tauU * tauU * Sm.GetValue(R0);\n"
  "\n"
  "        const float tauS = -tauU;\n"
  "        const float cfS  = -cf;\n"
  "        AscendC::Muls(Sm[T3], Sm[P0], tauS, np);\n"
  "        AscendC::Axpy(Sm[T3], Sm[tA + k * pad], cfS, np);\n",
  "        // ---- [阶段A] SYNC-3 整对已删除；cf 走全矢量链（§2.8 逐位等价）\n"
  "        AscendC::Mul (Lane[sScr], Lane[sTau], Lane[sTau], 1u);   // fl(tauU*taul)\n"
  "        AscendC::Muls(Lane[sScr], Lane[sScr], -0.5f,     1u);    // -0.5*fl(tauU^2)\n"
  "        AscendC::Mul (Lane[sCfS], Lane[sScr], Sm[R0],    1u);    // cf\n"
  "        AscendC::Muls(Lane[sCfS], Lane[sCfS], -1.0f,     1u);    // cfS = -cf\n"
  "        AscendC::Gather(Lane[sBC], Lane[sTauS], LaneU[sZT], 0u, np);\n"
  "        AscendC::Mul   (Sm[T3], Sm[P0], Lane[sBC], np);          // 替代 :4028 Muls(...,tauS,np)\n"
  "        AscendC::Gather(Lane[sBC], Lane[sCfS], LaneU[sZT], 0u, np);\n"
  "        AscendC::MulAddDst(Sm[T3], Sm[tA + k * pad], Lane[sBC], np);  // 替代 :4029 Axpy(...,cfS,np)\n")


def main():
    src = SRC.read_bytes()
    print("SRC %s bytes=%d md5=%s" % (SRC, len(src), md5b(src)))
    if md5b(src) != "b86cd8ebb3b0f99c0c34ebd1340d87e1":
        print("REFUSE: 基线 md5 不是 b86cd8eb，拒绝打补丁")
        return 1
    out = src
    for num, note, old, new in PATCHES:
        ob = old.encode("utf-8")
        nb = new.encode("utf-8")
        c = out.count(ob)
        status = "OK" if c == 1 else "FAIL"
        print("  %-10s %-58s hits=%d %s" % (num, note, c, status))
        if c != 1:
            print("REFUSE: 该替换命中 %d 次，整体放弃，不写文件" % c)
            return 1
        out = out.replace(ob, nb)
    DSTDIR.mkdir(parents=True, exist_ok=True)
    dst = DSTDIR / "linalg_eigh.cpp"
    dst.write_bytes(out)
    print("DST %s bytes=%d md5=%s delta=%+d"
          % (dst, len(out), md5b(out), len(out) - len(src)))
    # 附带把 tiling 头也带过去
    for f in ("linalg_eigh_tiling.h", "tiling_key_linalg_eigh.h"):
        (DSTDIR / f).write_bytes((HERE / "var_base" / f).read_bytes())
    print("tiling headers copied")
    return 0


if __name__ == "__main__":
    sys.exit(main())
