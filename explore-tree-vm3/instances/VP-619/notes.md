# VP-619 · lstsq R=32 转置块（单变量验证）

1. **怎么测**：从 `lstsq/work/W24-V604-rtile/W24-V604-r32/code` 拷到 `lstsq/work/W25-V619-r32/code`（6 文件），`diff -ru` 对 `W20-V228-colscale-lastslot/code` 只有 `op_kernel/linalg_lstsq.cpp` L57/L114 两行 `R = 8u` → `32u`。
2. **编译/合规**：`bash /home/wzh/go/verimode3/tools/build_variant.sh <code> VP-619-r32 --build-only` → rc=0；`python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py <code>` → 规则 1/2/3 全 0。
3. **bit 级**：官方 harness 不 dump solution；复制 `cpu_sim_main.cpp` 到 `/tmp/vm3-VP-619-dump/main_dump.cpp` 插 21 行 dump（不改共享文件），用 `DUMP_SOL_PATH/DUMP_RES_PATH` 导出。m=128/n=64/k=4/b=1 与 m=100/n=32/k=2/b=2 两个 shape：solution/residuals 与 V228 `cmp` 差异 0 字节。
4. **坑**：V228 的 lastslot 置零（L336-338）使本地必报 `bad_sol=1/bad_res=1`，与 R 无关，不能当 FAIL。
5. **真机 time 来源（只读）**：`_cdp_poll.js` 会把返回体截断到 4000 字符 → parse-fail；改为自写 `evidence/q.js`（从 stdin 喂 node，`type \\wsl.localhost\...\q.js | node - <sid>`，需 `NODE_PATH=<bot>/node_modules`）。注意 node `-` 模式脚本里**不能**用名为 `URL` 的常量（会遮蔽全局 URL 让 undici 崩）。
6. **实测**：R=16(6ad71622) sum=990951µs；V228 基线(6ad6008f，pr 指纹 12/12 相同) sum=991098µs → Δ=-0.015%；V603-Axpy(6ad716f3) sum=555397µs（vs V228 −43.96%，反证 6ad6008f 即 V228）。**R=16 并不比 V228 慢 29%**；+78.4% 是相对 Axpy。
7. **R=32 真机 time 缺失**：本实例禁提交，`submit/worker.py` 未运行，`state/queue.db` 无 VP-619 条目 ⇒ J4 无法判读，verdict=INCONCLUSIVE。候选 payload 见 `evidence/J3-candidate-payload.json`（提交后 latest 会从 Axpy 切到 R=32，pr 不变、time 预期持平）。
8. **复现**：`bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W25-V619-r32/code VP-619-r32 --m=128 --n=64 --k=4 --batch=1 --cores=1`。
