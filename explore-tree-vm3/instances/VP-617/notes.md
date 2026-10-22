# VP-617 notes（W25-E12 · eigh n>128 的 12/12 Fail 根因审计）

- **怎么测**：① 用 sid 反查 CHANGELOG（本地 + Desktop 总库）确认 3 个提交的身份与耗时，并纠正任务书把 `6ad30845`（safe128, 6/12 **Pass**）当成 Fail；② 对 N200OPT（`submit/code` kernel md5 `936c99bc`）与 safe200（`cannlab-kit/variants/safe200`）逐段复算 UB/GM 布局（`evidence/layout_audit.py`）；③ 在 CPU sim 跑 n=200（用 N200OPT 本体），并把 sim 的 64 MB 固定 workspace 换成「精确切片 + 3 MB canary」做越界实证与修复验证。
- **结论**：UB 侧无越界（59,328 / 7,424 B ≪ 188,416 B）；但 N200OPT 在 `n>128` 确证越界 1.93 MB/核（`ZBT = QB+n*n` 单位错），canary 实测 dirty 318,870 B、起点 1,612,416 B 与静态预测逐字节吻合，改 `ZBT = P+n*n` 后 dirty=0 且 pr_V=1.0 不变。N200GM 无该分支也 12/12 Fail（412 s）⇒ 时间墙仍是必要解释。整批 verdict：INCONCLUSIVE（J1 缺平台原始响应存档）。
- **坑**：任务书给的 3 个 sid 有 1 个不是 Fail；`variants/{N200GM,N200OPT}` 不存在（真身在 Desktop `versions/` 与 `submit/code`）；系统 python3 无 numpy（要 `PYTHONPATH=/home/wzh/go/pylibs`）；sim dump 是 1.3 MB 原始矩阵（要 `check_sim.py` 才对拍）；`app` 链接后需 `LD_LIBRARY_PATH` 才能跑；sim 的固定 64 MB workspace 是**假阴性来源**。
- **复现**：
  - `cd ~/go/cannjudge/eigh && OUT=/tmp/dstedc_sim_build_VP617 bash work/dstedc/sim/run.sh 200 1 0 5 /tmp/n200-s5.txt`
  - `cd ~/go/cannjudge/eigh && PYTHONPATH=/home/wzh/go/pylibs python3 work/dstedc/sim/check_sim.py /tmp/n200-s5.txt`
  - `python3 /home/wzh/go/verimode3/instances/VP-617/evidence/layout_audit.py layout-audit.json`
  - canary/修复：见 `evidence/J4-J5-death-cause-card.md` 第 2 段的 `-DEIGH_KERNEL_PATH=` 编译流程（复用 `/tmp/dstedc_sim_build_VP617/{m_canary.o,k.o}`）。
- **纪律**：未调用任何平台提交接口；未写其它实例目录；产物写在 `instances/VP-617/`（任务书建议的 `eigh/work`+`docs/` 因纪律 §四.2 只允许写实例目录而未使用）。
