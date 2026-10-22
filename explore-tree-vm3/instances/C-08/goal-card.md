# 目标卡 · C-08

- 假设：InitBuffer 尺寸由 tiling 成员直接计算后被折叠为常量，导致第二次进入时 UB 分配尺寸与首次不一致（或优化器误判），阻断折叠可规避
- 判据：

```
1) 改动要求：在 Process() 里引入运行时不可折叠但等价的尺寸变量 `const uint32_t rtA = (mA == 0x7fffffffu) ? 1u : mMp; const uint32_t rtN = (mN == 0x7fffffffu) ? 1u : mN; const uint32_t rtK = (mK == 0x7fffffffu) ? 1u : mK;`，并用 rtA/rtN/rtK 替换 InitBuffer 尺寸表达式里的 mMp/mN/mK（含 tSol 的 (mN*mK+7)/8*32）；**保留 v13 已有的 tRow/tT 取 max 逻辑**，只替换变量来源
1b) 硬性：`grep -c "PRINTF" $V/code/op_kernel/linalg_lstsq.cpp` 必须 >= 7（删 PRINTF 会真机 Runtime Error）；不得改数值算法（tsum_add/alpha/beta/回代/residuals 公式）
2) 合规：`cd /home/wzh/go/cannjudge/lstsq && /home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py $V/code` 退出码 0 且输出含“提交红线（规则1+规则2）0 违规”
3) 本地两档必须 PASS：`bash /tmp/vm3-lane/build_and_check.sh $V c08`，输出中 `[c08/b4] ... => PASS` 与 `[c08/b3] ... => PASS` 同时成立
4) 写 `$V/CHANGELOG.md`：改动摘要（含 diff 行数）/ 两档结果 / 真机预期信号 / falsifies
5) 任一不满足 → verdict=FAIL，并在 evidence 给出首个失败点

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：25 分钟
