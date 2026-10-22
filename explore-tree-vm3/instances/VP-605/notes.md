# VP-605 · W33 B2 · Householder tau/beta/denom 双字化

**怎么测的**：`cp -a` 基线 `work/W32-V712-nonzero-clear/code → /tmp/vm3-VP-605-tau2f/code`，用
`evidence/variant-code/op_kernel/linalg_lstsq.cpp`（md5=e195167a…，由 `evidence/b2_patch_twofloat.py` 生成）覆盖 kernel；
只改 QR 列循环内 3 处（base L290-293/298/327/333/357）：xnorm 的 `ss+ssC` 走 `tsum_add` 后再对 sqrt 做一阶牛顿修正；
beta 用缩放公式算 (bmH,bmL) 并按 dβ/dx=x/β 传播 xnorm.lo；tau/denom 用 TwoSum 分子 + Dekker TwoProduct 残差商得
(tauH,tauL)/(dnH,dnE)，其 lo 位进入 v=col/denom 与三处 w。未新增模块级函数，diff 天然局限 QR 循环内。
本地两 shape 按 W33 同波约定：`--m=64 --n=16 --k=1`（A）与 `--m=64 --n=64 --k=8`（B），batch=1 cores=1 seed=7。

**结论**：§三 三条判据全满足 ⇒ verdict=PASS（A 3.143e-06→8.306e-07 margin 0.011→0.007；B 1.212e-04→1.038e-04
margin 0.042→0.137，bad_sol=bad_res=0）。但假设「tau 的舍入差异决定 R 与 golden 偏差、双字可再压缩」**未获支持**：
seed1-4 均值 margin A 0.017→0.011(1.55x 好)、B 0.097→0.104(0.93x 略差)、额外 m=256 0.070→0.090(0.78x 差)，
逐 seed 散布 0.46x~4.88x ⇒ 增益在 seed 噪声带内，与 W19 VP-303「补偿型变体只带来 ±10% 涨落」一致。

**坑**：① 手跑 `app_cpu` 必须先 `source /home/wzh/go/ascend/cann/set_env.sh`；② 归档的 `evidence/variant-code` 只存了
`op_kernel/linalg_lstsq.cpp`，直接拿它当 code dir 会报 `linalg_lstsq_tiling.h: No such file` —— 必须 `cp -a` 完整基线
再覆盖 kernel；③ 判据 3 校验要用 base 行号夹在 QR 首尾注释之间，加行后 new 侧行号会整体下移，只看 new 侧会误报越界；
④ `margin` 与 `sol_worst_rel` 不同元素（B 出现 worst_rel 变好而 margin 差 3.3x）。

**复现**：
```bash
cp -a /home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code /tmp/vm3-VP-605-tau2f/code
cp instances/VP-605/evidence/variant-code/op_kernel/linalg_lstsq.cpp /tmp/vm3-VP-605-tau2f/code/op_kernel/
bash tools/build_variant.sh /tmp/vm3-VP-605-tau2f/code VP-605t2f --m=64 --n=64 --k=8 --batch=1 --cores=1 --seed=7 --retries=1
python3 instances/VP-605/evidence/recheck_criteria.py \
  /home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code/op_kernel/linalg_lstsq.cpp \
  instances/VP-605/evidence/variant-code/op_kernel/linalg_lstsq.cpp   # CRIT2/CRIT3=True
```
变体未写 `lstsq/work/`（§四.2 边界），故 `submit_variant` 留空；要入队由主控
`cp -a /tmp/vm3-VP-605-tau2f/code /home/wzh/go/cannjudge/lstsq/work/W33-V605-b2-tau2f/code` 后 `submit_gate_lstsq.sh --variant W33-V605-b2-tau2f`。
