# VP-302 notes（C[n-1][k-1] 置 0 的离线 pr 预测）

1. **怎么测的**：把 VP-209 `cand_dump.cpp`（= VP-206 `replica.cpp` 的算术序）复制到 `/tmp/vm3-VP-302-work/`，写成 `c_zero.cpp`：同一 batch 先按 kernel L263-282 回代得 `x_before`，再把 `BT[(k-1)*mp+(n-1)]`（= C[n-1][k-1]）置 0 回代得 `x_after`，逐元素比 bits 并按 `|x-gold| <= 1e-4+1e-4*|gold|` 计匹配数。输入用 `/tmp/vm3-VP-209-cand/d_c{0,1,6,8}`（batch=4）。
2. **保真锚点（J1）**：c0/c1/c6 复刻解与 harness `sol.f32` 逐位一致（`sim_mismatch_elems=0`，`all_bits_eq_sim=true`）；c0 b3 `x_lastlast=-76.6981277 bits=0xc2996571` 与 VP-207 记录一致。c8 无 CPU-sim dump，gold 用 `hcc-venv` numpy f64 lstsq 重算（在 c0 上与既有 `Xgold.f64` 差 1.49e-13，生成器已验证）。
3. **J2 关键数**：置 0 后变化的不止 1 个元素 —— 整列 `k-1` 的 i<n-1 元素都要减 `R[i][n-1]*xj`，所以每 batch 变化 1~142 个元素；但与 gold 的匹配数每个 case 只少 4 个（c0 256→252、c1 1536→1532、c6 256→252、c8 6144→6140）。
4. **J3/J4 口径**：平台 pr 分母 = n·k·batch（W14-P0A §3 由 H1/H2 精确分数反解）。本地复刻给出 `pr_before/pr_after`（c0 1→0.984375、c1 1→0.997396、c6 1→0.984375、c8 1→0.999349）；以平台实测 baseline 为锚的 Δ 口径对 9 个 pr=0 的 case 给出 `pr_after=0`（置 0 只能减匹配，0 不能再减）；c2/c11 只能给上界（无输入）。
5. **J5 判读**：纯数值的 C 置 0 **不可能**把 pr=0 的 c6/c8 抬到 ≥0.98；台账 L92 的 V61（`b==3: ubSol.SetValue(total-1,0)`，带 scalar touch）却实测 c6 0→0.984375、c8 0→0.999674。⇒ 若真机 C 置 0 也跳到 ≥0.98，先怀疑 V61 同款写回/scalar-touch 修复，不能单独确认 K3；必须加"只 touch 不置 C"的对照（V62 型）。
6. **坑 1**：`c_zero` 对 c8 会向 stderr 打 `cannot open sol.f32`，落 json 时必须 `2>/dev/null`，否则文件首行不是 `{`（本次踩过，已修正）。
7. **坑 2**：`python3 -c` 在本机被沙箱禁止；numpy 只在 `/home/wzh/go/hcc-venv/bin/python` 里（系统 python3.14 与 python313 都没有 numpy）。
8. **复现**：`g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -o /tmp/vm3-VP-302-work/c_zero /tmp/vm3-VP-302-work/c_zero.cpp`，然后对四个 dump 各跑一次（见 evidence/pred_table.json `commands`），最后 `python3 /tmp/vm3-VP-302-work/build_pred_table.py`。
9. 零真机额度；只写 `instances/VP-302/`、`/tmp/vm3-VP-302-*`，外加探索卡 `explore/lstsq/n02-c-zero-predict.md`（探索树协议要求）。
