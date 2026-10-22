# VP-612 · eigh n=50 反号独立复现（不实现修复）

- **结论 FAIL**：平台口径 uplo=0 下 117 次本地 sim 中真整列反号最多 1/150=0.67%，从未达平台 2%（=3 列）。「f32 + 大动态范围/近简并」不能复现 tc4 的 2% 反号 → 输入侧假设否证。
- **怎么测**：仓库版 `SIM_A_DIST=lcg/randn/widespec/pairs/nearmerge/clustered`（6 族）+ /tmp 副本新增 `diag_range/repeat_eig/sign_conv/pos_mat/offdiag_dom`（5 个生成器，只在 /tmp 编译，未动仓库共享 `sim_main.cpp`，md5 39fa248e 前后一致）。共 12 族 ×3 seed + 22 参数配置 ×2 seed + 3 族 ×12 seed = 117 次 `app 50 3 <uplo> <seed>`。
- **坑 1**：`run.sh` 第 3 参数是**数字** uplo（`atoi(argv[3])`，0=lower 1=upper），任务书里的 `U` 传进去会变成 0（lower），不是 upper。
- **坑 2**：`nearmerge(gap=1e-7)`、`clustered`、`repeat_eig`、`pairs(n=12)` 会让 kernel 输出 150/150 列 NaN（与 VP-606 结论一致，属已排除方向，本次为统一严格口径下的复测）；NaN≠反号，别把 `dot=nan` 或含 1e30 污染值的列当反号，统计必须区分 `finite & |dot|≈1 & dot<0`。
- **坑 3**：极端 log 谱（1e-8..1e8 等）能造出 1 列真反号，但伴随 8~17 列 NaN、pr_V 掉到 0.88~0.94，与平台 tc4 pr=0.980 无 NaN 形态不符，不能算复现。
- **新发现（需下游注意）**：`uplo=1` 时**同一批输入**出现 16.7%~28.0% 整列反号（元素 45.8%~55.0%），但 `|dot|=1.000`、`VᵀV-I≤3.3e-8`、`||V diag(w)Vᵀ-A||/||A||≤1.9e-7` ⇒ 是**纯符号约定差**，不是数值错；若平台走 upper 则 pr 应≈0.5，与实测 0.985 矛盾，故不是平台 2% 的来源。
- **复现命令**：
  `cd /home/wzh/go/cannjudge/eigh && source /home/wzh/go/ascend/cann/set_env.sh && export PYTHONPATH=/home/wzh/go/pylibs && SIM_A_DIST=lcg bash work/dstedc/sim/run.sh 50 3 0 1 /tmp/vm3-VP-612-sim/o.txt && python3 work/dstedc/sim/check_sim.py /tmp/vm3-VP-612-sim/o.txt`
  扩展版：`bash /tmp/vm3-VP-612-sim/build_tmp.sh && SIM_A_DIST=diag_range SIM_DR_LO=1e-8 SIM_DR_HI=1e6 SIM_DR_LOG=1 /tmp/vm3-VP-612-sim/build_tmp/app 50 3 0 2 /tmp/vm3-VP-612-sim/o2.txt && python3 /tmp/vm3-VP-612-sim/report.py /tmp/vm3-VP-612-sim/o2.txt`
- 脚本与 patch 已归档 `eigh/work/W25-V612-repro/`，结论文档 `eigh/docs/W25-VP612-repro.md`。
