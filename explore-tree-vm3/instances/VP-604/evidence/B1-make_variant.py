import sys, pathlib
p = pathlib.Path("/tmp/vm3-VP-604-variant/op_kernel/linalg_lstsq.cpp")
s = p.read_text()

def rep(old, new, tag):
    n = s.count(old)
    assert n == 1, f"{tag}: count={n}"
    return s.replace(old, new)

# 1) lo 缓冲声明
s = rep(
"        AscendC::TBuf<AscendC::TPosition::VECCALC> tRow, tT, tCol, tC, tV, tX, tSol;\n",
"        AscendC::TBuf<AscendC::TPosition::VECCALC> tRow, tT, tCol, tC, tV, tX, tSol;\n"
"        // [W33-V604 / B1] 回代双字：hi 复用 tX(ubX)，lo 用 tXlo（各 mMp 个 float）\n"
"        AscendC::TBuf<AscendC::TPosition::VECCALC> tXlo;\n", "declare")

# 2) InitBuffer
s = rep(
"        pipe.InitBuffer(tX, mMp * (uint32_t)sizeof(float) + 32u);\n",
"        pipe.InitBuffer(tX, mMp * (uint32_t)sizeof(float) + 32u);\n"
"        pipe.InitBuffer(tXlo, mMp * (uint32_t)sizeof(float) + 32u);   // [W33-V604] 回代 lo\n", "initbuf")

# 3) Get
s = rep(
"        AscendC::LocalTensor<float> ubX = tX.Get<float>();\n",
"        AscendC::LocalTensor<float> ubX = tX.Get<float>();\n"
"        AscendC::LocalTensor<float> ubXlo = tXlo.Get<float>();   // [W33-V604] 回代 lo\n", "get")

# 4) 调用点
s = rep(
"            SolveOne(b, ubRow, ubT, ubCol, ubC, ubV, ubX, ubSol, ubS, ubMul, ubRed, ubWork);\n",
"            SolveOne(b, ubRow, ubT, ubCol, ubC, ubV, ubX, ubXlo, ubSol, ubS, ubMul, ubRed, ubWork);\n", "callsite")

# 5) 签名
s = rep(
"                                    AscendC::LocalTensor<float> ubX,\n"
"                                    AscendC::LocalTensor<float> ubSol,\n",
"                                    AscendC::LocalTensor<float> ubX,\n"
"                                    AscendC::LocalTensor<float> ubXlo,\n"
"                                    AscendC::LocalTensor<float> ubSol,\n", "signature")

# 6) 回代段
old_body = '''        // ---------- 4) 回代（按列，右到左）：解 R X = C ----------
        for (uint32_t c = 0; c < mK; ++c) {
            const uint64_t bCol = btBase + (uint64_t)c * mMp;
            AscendC::DataCopyExtParams cpCol(1, colBytes, 0, 0, 0);
            AscendC::DataCopyPad(ubX, mWs[bCol], cpCol, pad0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
            for (int32_t jj = (int32_t)mN - 1; jj >= 0; --jj) {
                const uint64_t colR = atBase + (uint64_t)jj * mMp;
                AscendC::DataCopyPad(ubCol, mWs[colR], cpCol, pad0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
                // W17-V76: 除零守卫（全 0 列 ⇒ R_jj=0），避免 0/0 = NaN
                const float djj = ubCol.GetValue((uint32_t)jj);
                const float xj = (djj != 0.0f) ? (ubX.GetValue((uint32_t)jj) / djj) : 0.0f;
                ubX.SetValue((uint32_t)jj, xj);
                for (uint32_t i = 0; i < (uint32_t)jj; ++i) {
                    ubX.SetValue(i, ubX.GetValue(i) - ubCol.GetValue(i) * xj);
                }
            }
            for (uint32_t i = 0; i < mN; ++i) {
                // W17-V76: 反缩放 x_j = y_j / s_j（s_j 下限 1e-30f）
                const float si = ubS.GetValue(i);
                const float invS = (si > 1e-30f) ? (1.0f / si) : 1e30f;
                ubSol.SetValue((uint64_t)i * mK + c, ubX.GetValue(i) * invS);
            }
        }
'''
new_body = '''        // ---------- 4) 回代（按列，右到左）：解 R X = C ----------
        // [W33-V604 / B1] 回代双字：hi = ubX、lo = ubXlo 两个缓冲。
        //   ubX[i] -= R[i][jj]*xj 的单次乘减改走 Dekker TwoProduct（tsum_mul）：
        //   乘积主字走 TwoSum 进 hi，乘积精确低字 e 累加进 lo；列末写回 hi+lo。
        for (uint32_t c = 0; c < mK; ++c) {
            const uint64_t bCol = btBase + (uint64_t)c * mMp;
            AscendC::DataCopyExtParams cpCol(1, colBytes, 0, 0, 0);
            AscendC::DataCopyPad(ubX, mWs[bCol], cpCol, pad0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
            for (uint32_t i = 0; i < mN; ++i) {
                ubXlo.SetValue(i, 0.0f);      // 右端项低字初值 0
            }
            for (int32_t jj = (int32_t)mN - 1; jj >= 0; --jj) {
                const uint64_t colR = atBase + (uint64_t)jj * mMp;
                AscendC::DataCopyPad(ubCol, mWs[colR], cpCol, pad0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evR);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);
                // W17-V76: 除零守卫（全 0 列 ⇒ R_jj=0），避免 0/0 = NaN
                const float djj = ubCol.GetValue((uint32_t)jj);
                // [W33-V604] 分子取双字合并值 (hi+lo) 再除
                const float num = ubX.GetValue((uint32_t)jj) + ubXlo.GetValue((uint32_t)jj);
                const float xj = (djj != 0.0f) ? (num / djj) : 0.0f;
                ubX.SetValue((uint32_t)jj, xj);
                ubXlo.SetValue((uint32_t)jj, 0.0f);
                for (uint32_t i = 0; i < (uint32_t)jj; ++i) {
                    // [W33-V604] 精确乘减：-R[i][jj]*xj 的主字 + 精确低字一起累加进 (hi,lo)
                    float hi = ubX.GetValue(i);
                    float lo = ubXlo.GetValue(i);
                    tsum_mul(hi, lo, -ubCol.GetValue(i), xj);
                    ubX.SetValue(i, hi);
                    ubXlo.SetValue(i, lo);
                }
            }
            for (uint32_t i = 0; i < mN; ++i) {
                // W17-V76: 反缩放 x_j = y_j / s_j（s_j 下限 1e-30f）
                const float si = ubS.GetValue(i);
                const float invS = (si > 1e-30f) ? (1.0f / si) : 1e30f;
                // [W33-V604] 列末 hi+lo 合并写回
                ubSol.SetValue((uint64_t)i * mK + c, (ubX.GetValue(i) + ubXlo.GetValue(i)) * invS);
            }
        }
'''
s = rep(old_body, new_body, "backsub")
p.write_text(s)
print("variant written, bytes=", len(s))
