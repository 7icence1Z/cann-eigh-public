# C-08 验证记录

- **怎么测**：`cp -r $SRC/work/v13-mixguard/code $V/code`，用 `/tmp/vm3-C-08-lane/apply.py`
  在 `Process()` 内加 `rtA/rtN/rtK`（恒假哨兵分支制造运行时数据依赖）并替换全部 `InitBuffer`
  尺寸来源；tRow/tT 的 max 逻辑原样保留。随后跑 `compliance_check.py` 与
  `build_and_check.sh $V c08`（b4=16x8x4 batch4 cores4，b3=32x16x4 batch3 cores3）。
- **结果**：合规 0 违规（exit 0）；b4 `PASS`（sol_worst_rel=2.119e-06，bad_sol=0/res=0）；
  b3 `PASS`（sol_worst_rel=2.086e-05，bad_sol=0/res=0）；两档 P0→P9 全打印、attempt=1、无 507035。
- **坑 1**：`grep -c "PRINTF"` 基线就是 7（P0/P1/P9/P2/P3/P4/P5），任何"清理注释"都可能把它压到 6 而
  触发真机 Runtime Error；本次一行未删。
- **坑 2**：`diff -u` 的退出码是 1（有差异），`build_and_check.sh` 的 `[result]` 行才是唯一判据；
  别把 diff 的非零退出当失败。
- **坑 3（机制层）**：`-O2 -S` 探针显示基线 `mMp*4+32` / `(n*k+7)/8*32+32` 本来就是运行时计算
  （tiling 是函数入参，编译器无从常量折叠），变体只是多出 3 条 `cmp/cmov`。也就是说"折叠"这一
  因果在通用编译器上未观测到；本地两档只能证明改动可编译、语义等价、不回归，折叠是否被阻断需
  真机/IR 侧信号。
- **复现**：`bash /tmp/vm3-lane/build_and_check.sh /tmp/vm3-C-08-lane/variant c08`（日志见 evidence/）。
