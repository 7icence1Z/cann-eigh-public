# VP-10 测试记录
- 执行指定脚本：`python3 tools/vp/vp10_shared_db_race.py --out /tmp/vm3-VP-10/transition-race.json`。
- A：50 个并发 init 全部成功；B：50 个并发 transition 全部成功。
- C：3 个 campaign 各进行 50 次 VERIFY→{RETRO, REVISE} 争用，每轮 1 次成功、49 次 REJECTED_ILLEGAL。
- 机器判据全部通过：seq 无空洞、无静默丢事件、无同一 from 的异目标双成功、最终状态匹配最后事件。
- 相同目标重复成功不作为 FAIL；本次每轮 VERIFY 只记录 1 次成功，未观察到重复成功。
- 重跑会清空并重建 `/tmp/vm3-VP-10`；结果 JSON 已保存于 `evidence/transition-race.json`，终端日志见 `evidence/vp10-run-output.txt`。

## 2026-10-17 21:05 CAS 守卫修复
- engine cmd_transition 改为 `UPDATE ... WHERE id=? AND state=?` + rowcount 检查（rowcount=0 → rollback + 『并发冲突』+ 退出码 2）。
- `python3 tools/cas_guard_test.py` ⇒ PASS（陈旧写 rowcount=0、final_state 保持 RETRO、无多余事件）。
- `python3 tools/vp/vp10_shared_db_race.py` ⇒ PASS（A/B 50-50，C 三轮 1 成 49 拒，seq/silent 均 0）。
