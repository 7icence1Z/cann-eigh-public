# VP-614 notes（E9 · eigh n=200 分块变体打包为 gate 候选）

- **做了什么**：把 VP-608 的 `work/W24-V608-nlargen/`（N200OPT + R=80 行块搬运）原样打包成 `variants/W25-V614-n200tile/`（4 文件，md5 源=目标），再跑编译 / diff 审计 / 本地数值 / 合规门禁，产 `submit-candidate` 与期望判读表。**未提交平台**。
- **怎么测**：
  1. J1 `cp -p` 4 文件 + `md5sum` 对照（kernel `44f062bd`…168,803B、host `3ff5efbe`…4,442B、tiling 428B/320B）。
  2. J2 `g++ -std=c++17 -fsyntax-only`（`source /home/wzh/go/ascend/cann/set_env.sh`，`INC`=tikicpulib+tikcfw+asc）→ `KERNEL_RC=0 HOST_RC=0`（脚本 `evidence/j2-build-cmd.sh`）。
  3. J3 `python3 evidence/j3-diff-audit.py`：底 `936c99bc` 复核 → hunk=5/+76/−33，DMA `60,147→1,482`（40.59×），`BR=80`（`137088/1600=85→80`）。
  4. J4 `EXTRA_DEF='-DEIGH_KERNEL_PATH="<变体>/op_kernel/linalg_eigh.cpp"' OUT=/tmp/vm3-VP-614-sim bash work/dstedc/sim/run.sh 200 1 0 5 <out>` + `PYTHONPATH=/home/wzh/go/pylibs python3 work/dstedc/sim/check_sim.py <out>` → `pr_V=1.000000`。
- **坑 1**：`run.sh` 默认编译 `submit/code`（=N200OPT 底），**必须带 `EXTRA_DEF` 才是变体**；日志里 `.../W25-V614-n200tile/op_kernel/linalg_eigh.cpp:2430` 可证（2430 = 新增块搬行）。
- **坑 2**：任务书入口写 `run.sh 200 1 U 5`，`uplo` 走 `std::atoi`，`U`→0 等价；VP-608 用 `0`。
- **坑 3**：VP-608 evidence 记 kernel 154,991B ≠ 当前 168,803B；已核全部改动标记均为 `[W24-VP608]`、host 与 vN200opt 逐字节相同 ⇒ 判 VP-608 记录笔误。
- **坑 4**：`check_sim.py` 需 `PYTHONPATH=/home/wzh/go/pylibs`（系统 python3 无 numpy）。
- **结论**：J1–J5 全绿 ⇒ PASS = 「可提交候选就绪」；但先验整批 405–420 s 仍超 181–412 s 墙、seed=1 `pr_V=0.995075` 继承既有缺陷 ⇒ 真机 1 发最可能 12/12 Fail，按判读表关闭 tridiag DMA 增量线。
- **复现**：见 `evidence/j2-build.md`、`evidence/j3-diff-audit.md`、`evidence/j4-sim.md` §复现命令；机器可读清单 `evidence/j5-submit-candidate.json`。
