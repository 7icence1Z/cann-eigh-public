# C-07 工作笔记（SolveOne 拆 3 函数）

- 做法：从 `lstsq/work/v13-mixguard/code` 复制到 `/tmp/vm3-C-07-lane/variant/code`，用行切片脚本 `/tmp/vm3-C-07-lane/work/split.py` 按原文件行号机械拼装（避免手抄改错算法行）：PhaseTranspose=原 1)+2) 段，PhaseQr=原 3) 段，PhaseBackSub=原 4)+5) 段，SolveOne 只剩 3 次调用。
- 关键坑：各阶段用到的基准地址（atBase/at0Base/btBase/bt0Base/aInBase/bInBase/solBase）必须在函数内用同一公式重算；未用到的 tensor 形参加 `(void)` 防 unused 噪声；脚本首次跑报 `seg() missing 1 required positional argument`（单行取值忘了给第二个参数），改成 `seg(n, n)[0]` 后过。
- 验证：`diff -u` 119 行、+62/−10，删除项只有旧签名 8 行 + PhaseTranspose 不需要的 `solBase/colBytes`，算法行零删改；`grep -c PRINTF` = 7（与基线相同）。
- 合规：`cd /home/wzh/go/cannjudge/lstsq && pyvenv/bin/python tools/compliance_check.py $V/code` → rc=0，输出“提交红线（规则1+规则2）0 违规”。
- 两档：`bash /tmp/vm3-lane/build_and_check.sh $V c07` → b4 PASS（sol_worst_rel=2.119e-06, bad_sol=0, res_worst_rel=2.408e-07, bad_res=0）、b3 PASS（2.086e-05 / 1.718e-07）。
- 旁证：同批 C-01 lane 日志的四个误差数值与本次逐位一致 ⇒ 拆分是数值中性的（C-01 是循环展开变体，非本实例产物，仅作参照）。
- 结论：判据 1/1b/2/3/4 全满足 → PASS；真机是否因此修复“循环二次进入失效”仍待真机验证（本实例只做假设的本地可验证部分）。
- 复现：`bash /tmp/vm3-C-07-lane/work/split.py && bash /tmp/vm3-lane/build_and_check.sh /tmp/vm3-C-07-lane/variant c07`（split 脚本读基线路径，需基线仍是 v13-mixguard）。
