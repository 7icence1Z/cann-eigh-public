# L-07 · 回代读入尾部脏数据（结论：假设不成立）

- 测法（静态）：`python3 instances/L-07/evidence/inst_index_trace.py /tmp/vm3-L-07/work/submit/code/op_kernel/linalg_lstsq.cpp /tmp/vm3-L-07/index_bounds.json`
  ⇒ 回代段（行 252-273）只有 7 个 ubX/ubCol 访问点，下标只有 `jj`（259 行，[0,n-1]）与 `i`（266 行 [0,jj-1]、270 行 [0,n-1]）。
- 测法（动态）：`bash instances/L-07/evidence/run_dyn.sh` —— 在 /tmp 副本给 7 个访问点套索引守卫。m=33(mMp=40) 实测 `maxXIdx=16 maxColIdx=16 violX=0 violCol=0 nlane=544`，与 m=32 完全相同 ⇒ mMp 变大不改变访问下标集合。
- 测法（对拍）：`bash instances/L-07/evidence/run_pair3.sh` —— 3 个 seed × {m=32,m=33} 六跑全 PASS，最差 rel 误差 3.39e-05(m=32) / 1.27e-05(m=33)，容差余量 ≤2%，无系统性劣化。
- 决定性反证：`bash instances/L-07/evidence/run_poison.sh` + `cmp_poison.sh` —— workspace 预填 0 / NaN / 1e30 三种初值，solution+residuals 数据行逐字节相同（data_sha256 4a29df12…），NaN 版无 nan/inf ⇒ 尾部 7 个 float 不参与任何计算。
- 布局补充：mMp=alignUp8(m)，列槽 [j*mMp,(j+1)*mMp)；m=33 的尾部 [33,40) 落在**本列**槽内，不含其它列数据（`layout_arith.py`）。
- 坑：判据 1/2 的措辞是"证明只访问前 n 个"，与任务书"全部判据满足即 PASS"字面冲突——本例判据 3/3 满足但假设被否决，故 verdict 记 FAIL（按 L-01 的 PASS=假设成立 口径），`criteria_met` 与 `hypothesis_confirmed` 两个附加键给出机器可读状态。
- 真实但不相关的观察：transpose 只写到第 m-1 行，padding [m,mMp) 从未初始化，却被 `colBytes=mMp*4` 的整列 DMA 搬入 UB 并整列回写；不影响结果（毒化已证），可选清理。
- 复现前先备好树：`mkdir -p /tmp/vm3-L-07/work && cp -r /home/wzh/go/cannjudge/lstsq/{submit,local} /tmp/vm3-L-07/work/`；构建 `LSTSQ_CPU_SIM_OUT=/tmp/vm3-L-07/buildA bash /tmp/vm3-L-07/work/local/cpu_sim/build_and_run_lstsq.sh --build-only`（约 3s）。
