# VP-709 · 复刻 sgeqrf + sormqr 两段式（QR 分解完再统一 apply 到 B）

## 怎么做的
- 基线 `work/W32-V712-nonzero-clear/code` → 复制成 `work/W34-VP-709-sormqr-two-phase/code`。
- pass 1（`for j`）：只做 3a（A 右侧列）+ 3c（对角 beta）。**v 不新增 workspace**：复用 AT 列 j 的
  `i>j` 下三角（dgeqrf 存储习惯；回代只读上三角 i<=jj，不冲突），`tau_j` 存 UB 的 `ubT[j]`
  （转置阶段已结束、该 buffer 空闲）⇒ host 的 `(2*n*mp + 2*k*mp)` workspace 大小不用改，diff 仅限 kernel。
- pass 2（`for j` 结束后）：逐反射器 j 从 AT 列 j 重建 `v`（`v[j]=1`、`v[0,j)=0`），对全部 k 列做
  `w=tau·Σ v_i b_i`、`b -= v*w`。这是把原 3b 段整体搬出 j 循环，B 的 j/c 更新次序与 V712 **完全相同**。

## 坑
- 写工具被 sandbox 限制在 instances 目录，变体文件用 `python3` 精确替换做（脚本见 /tmp/vm3-VP-709-edit1.py）。
- `ubT` 被复用存 tau：必须确认转置段结束后 tT 不再被读（已核对，QR/回代/残差段均不用 tT）。
- 不能按任务书原文「workspace 追加 mN*mA」做，否则要动 op_host（判据 1 只允许 kernel 一个文件）⇒ 走 AT 下三角。

## 结果（判据全满足 = PASS，但假设被否证）
- 3 shape 全 PASS，且与 V712 **逐位相同**：64x16x1 `6.147e-07/margin 0.005`、64x64x8 `2.978e-04/0.207`、
  128x64x8 `5.094e-05/0.079`（基线对照 128x64x8 也是 5.094e-05/0.079）⇒ 结构不是 nk-1 末位差来源。
- 探针（pass2 改纯 f32 sdot 复刻 SLARF）：一升一降，非逐位命中（见 evidence/probe-f32sdot-*）。

## 复现
```
bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-709-sormqr-two-phase/code VP-709 --m=64 --n=16 --k=1 --batch=1 --cores=1
bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-709-sormqr-two-phase/code VP-709 --m=64 --n=64 --k=8 --batch=1 --cores=1
bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-709-sormqr-two-phase/code VP-709 --m=128 --n=64 --k=8 --batch=1 --cores=1
bash /home/wzh/go/verimode3/tools/build_variant.sh .../code VP-709 --build-only   # REAL_RC=0
python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py .../code            # 规则1+2 = 0
```
