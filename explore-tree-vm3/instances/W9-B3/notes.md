# W9-B3 · 打印 solBase 与 solution 指针（诊断）

**结论**：PASS —— 差异仅本 VP 规定改动；合规 0 违规；b4/b3 双档编译+运行均通过；PRINTF 8 条（含新增 P5a）；仿真打印证明 solBase = b·n·k 与 solution 基址一致。

## 怎么测的
1. `diff -u submit/code/op_kernel/linalg_lstsq.cpp $V/code/op_kernel/linalg_lstsq.cpp` → 仅 3 hunk：`+mSolAddr=(uint64_t)solution`（Init）、`+P5a` PRINTF（Process）、`+uint64_t mSolAddr`（成员）。host 同名文件 diff 为空。
2. `pyvenv/bin/python tools/compliance_check.py $V/code` → rc=0，规则 1/2/3 各 0。
3. `bash /tmp/vm3-lane/build_and_check.sh $V w9b3` → 两档均 rc=0，日志含 `[3/3] 运行`，无 `error:`/`undefined reference`。
4. PRINTF 计数 `grep -c` = 8 ≥ 1（新增 P5a 同时打 solBase 与 mSolAddr）。

## 数值证据（仿真 P5a 实测，元素偏移，非字节）
- b4（m=16 n=8 k=4，nk=32）：b=0→solBase=0，1→32，2→64，3→96；addr 恒为 1190505984。
- b3（m=32 n=16 k=4，nk=64）：b=0→0，1→64，2→128；addr 恒为 1361997056。
- 算式即 `solBase = b*mN*mK`（kernel:122），用于 `mSolGm[solBase]`（kernel:286，元素索引）；golden 比较按 `batch*n*k` 全 buffer 逐元素（cpu_sim_main.cpp:272-287），bad_sol=0 反证写入位置正确。

## 坑 / 局限
- 仿真地址为 host 指针掩码 `&0x7fffffff`，不等价真机 GM 地址；真机 PRINTF 回读尚未取得，本 VP 只证明算式与打印就绪。
- build 走全局 flock，与其它实例串行；不要并行重跑。

## 复现
```
V=/home/wzh/go/cannjudge/lstsq/work/W9-B3-addr-echo
cd /home/wzh/go/cannjudge/lstsq
diff -u submit/code/op_kernel/linalg_lstsq.cpp $V/code/op_kernel/linalg_lstsq.cpp
/home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py $V/code
bash /tmp/vm3-lane/build_and_check.sh $V w9b3
grep -nE "P5a|\[result\]" /tmp/vm3-lane/w9b3-*.log
```
