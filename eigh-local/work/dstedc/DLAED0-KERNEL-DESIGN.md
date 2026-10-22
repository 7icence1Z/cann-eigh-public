# DLAED0 → Ascend C kernel 化设计稿（dstedc 步 7-8）

> 依据：`work/dstedc/dstedc_lapack.py::dlaed0_2`（1001–1095）+ `dstedc_tridiag`（1099–1204）。
> **关键：蓝本已是 LAPACK 的迭代结构（IWORK/SUBPBS 循环，非递归）⇒ 无需递归改造。**

## 1. 顶层流程

```
① IWORK/SUBPBS：IWORK[1]=n；while IWORK[SUBPBS] > SMLSIZ:
      for J = SUBPBS..1 降序: IWORK[2J]=(IWORK[J]+1)/2; IWORK[2J-1]=IWORK[J]/2
      SUBPBS *= 2
   然后 IWORK[J] += IWORK[J-1]（J=2..SUBPBS）⇒ 累积切点；SPM1 = SUBPBS-1
② 对角修正：i=1..SPM1：SUBMAT=IWORK[i]+1; SMM1=SUBMAT-1
      D[SMM1] -= |E[SMM1]| ; D[SUBMAT] -= |E[SMM1]|
③ 叶子：i=0..SPM1：SUBMAT/MATSIZ 由 IWORK 得；C.dsteqr(dsub, esub) → (w, Zsub)
      ★ 排序补偿：λ 升序 + Z 列同步（1042–1048）
      写回 D[SUBMAT..] 与 Q 子块（步长 n）；INDXQ[SUBMAT..IWORK[i+1]] = 1..MATSIZ
④ 逐级合并：CURLVL=1；while SUBPBS>1：SPM2=SUBPBS-2；CURPRB=0；I=0；
      while I<=SPM2：SUBMAT/MATSIZ/MSD2 由 IWORK 得；RHO=|E[SUBMAT-1]|
         dlaed1(MATSIZ, D[SUBMAT..], Q 子块, INDXQ[SUBMAT..], RHO, MSD2)
         I+=2；CURPRB+=1
      SUBPBS/=2；CURLVL+=1
⑤ 最终重排：按 INDXQ 把 D/Q 重排（1082–1093）
```

## 2. UB 段需求（two-float 逻辑槽，A1 = n≤64）

| 段 | 槽数 | 备注 |
|---|---|---|
| `IWORK`/`SUBPBS` | 2*(log2 n+1)+2 | **int32**（单独 InitBuffer） |
| `ZTMP` | ≤ SMLSIZ² = 625 | 叶子 dsteqr 的连续 Z（**步长 = MATSIZ**）——不能直接写 Q 子块 |
| `Z`（dlaed1 构造） | n+1 | |
| `SB`（dlaed3 的 S） | max((N1+1)K, NK)+8 ≤ n²+8 | |
| `Q2`（dlaed2/3） | **n² + 2n + 8** | ⚠️ 比早前预估大（蓝本 731 行） |
| 其余 | 复用既有段 | DLAMBDA/W/INDX*/CTOT |

**m1Floats 更新**：`(n<=25) ? 6n²+10n+16 : (n<=64) ? 8n²+16n+64 : 8`
- n=64 ⇒ tM1 ≈ 8·4096 = 32768 floats = **131KB**；+tA/tQ(32KB)+tw+int32 ≈ **164KB < 188416B ✓**（余量 ~24KB，紧）
- n=128 ⇒ ≈524KB ✗ ⇒ 必须 A2（GM workspace，`workspace` 形参目前完全未用）

## 3. 接线（步 9）

```cpp
M1DTridiag(t, AB, DB, EB, TB, VB, n);
if (n <= 25) {
    /* 既有：M1DDsteqr + M1DSortZ */
} else if (n <= 64) {
    M1DDlaed0(t, n, DB, EB, ZB /*Q*/, ZBZ, SB, DLAMBDAB, WB, Q2B,
              iworkT, IWORKB, indxqT, INDXQB, indxT, INDXB, indxcT, INDXCB,
              indxpT, INDXPB, ctotT, CTOTB, CB, SBt);
} else { return; }   /* 保护 return（A2 前） */
M1DBacktransform(t, ZB, VB, TB, n, Qout);
```

- **int32 buffer**：`TBuf<TPosition::VECCALC> tI; pipe.InitBuffer(tI, szI); LocalTensor<int32_t> it = tI.Get<int32_t>();`
- **保护 return 更新**：把新 m1Floats 与 int32 段一并计入 UB 检查。

## 4. 验证路径（★ 端到端是最终判据）

1. `unit_dlaed0.cpp`：随机三对角 (d,e)，n ∈ {26,40,64}，与蓝本 `dlaed0_2` 对拍（λ 相对误差 + Q 逐列符号）。
2. **`run.sh`（端到端）**：n=26..64 与 numpy golden 对拍（`check_sim.py`，`error_ratio ≤ 1e-4`）。
   **这一步同时判定 dlaed2 的 18/150 分类顺序差异是否致命。**
3. 全绿后平台提交（单变量：n>25 → dstedc A1；预期 tc4/tc10=(50,3) → 1.0，+2 Pass）。

## 5. 已知坑

- **dlaed2 的 INDXQ 隐式假设**（见 CHANGELOG 三条新坑之一）：叶子写回的 INDXQ 必须是 1..MATSIZ **顺序**，D 必须升序。
- **排序补偿是两处**：叶子（dsteqr 后）与最终（1082–1093）。
- **Dlamrg 的 indexBase**：1-based 对齐需传 `INDXQB + 1`（其 out 从 0 开始）；`aBase` 是**物理 float 索引**（two-float ⇒ ×2）。
- **Q 子块步长恒为 n**；`ZTMP` 是独立连续块（步长 = MATSIZ）。
- **INDXP 的 K2 区域**：`k2` 从 n+1 递减，写 `INDXP[1..N]`；`k2+ii` 最大到 n。
