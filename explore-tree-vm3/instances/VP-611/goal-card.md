# 目标卡 · VP-611

- 假设：tc4/tc10（n=50,b=3）的 ~2% 反号来自 dsteqr 缺失 ISCALE/DLASCL 缩放段（VP-606 J1-D4 唯一未被排除的结构差异）；按 dsteqr.f L267-L290 + L516-L527 补回后，大动态范围输入下反号率下降，pr 从 0.9801/0.9804 到 1.0。
- 判据：

```
J1 从 work/lapack-src/dsteqr.f 抄出 ISCALE 段（ANORM / SSFMAX / SSFMIN / 缩放 / 回缩放），逐行标注 LAPACK 行号。
J2 产出变体：只加缩放段（≤70 行 diff，不改其它常量），语法编译 rc=0。
J3 本地 n=50 b=3 用 4 种分布（含大动态范围：SIM_A_DIST 可选值 + 自定义 diag 跨 1e-6..1e6）各 3 seed 跑，给反号率表（基线 vs 变体）。
J4 判定：任一分布上反号率下降 ≥50% → PASS 并产 submit-candidate；全 0 或上升 → FAIL 写死因。
J5 产 submit-candidate（目录落到 gate 可读位置）+ 期望 pr 判读表。
node_id=w25-e6-iscale。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：60 分钟
