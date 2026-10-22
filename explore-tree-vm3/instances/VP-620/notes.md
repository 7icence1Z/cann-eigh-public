# VP-620 · eigh 回滚包（O1）

- 怎么测：先 `md5sum`+`stat` 对拍 `submit/code` 与 `variants/{safe128,baseline}` 的 4 文件，再用 `grep "if (n > 128"` 判谱系；
  结论是 `submit/code` 已在 2026-10-20 09:18/09:42 被 `[N200OPT]` 覆盖（kernel md5 `936c99bc…`，无 n>128 return 守卫），
  01:53 基态是 `variants/safe128`（kernel `ac1924d7…`，`op_kernel/linalg_eigh.cpp:2707` 有 `n > 128 → return`）。
- 重建：`cp -p variants/safe128/{op_host,op_kernel}/*` → `variants/W25-V620-baseline/`（只 4 文件），逐文件 `md5sum` 4/4 相同；
  kernel sha256 `6bc4666e…` 与 `work/W24-V610-rowdma/SHA256SUMS` 里标注的「基底 safe128」逐字符一致（交叉印证）。
- 编译：`bash /tmp/vm3-VP-620-build/check_build.sh`（由 `submit/check_build.sh` 复制，仅把 `D=` 指向新 variant）→ `kernel 语法 OK`/`host 语法 OK`/rc=0。
- 合规：`work/nightly/tools/compliance_check.py variants/W25-V620-baseline` → 规则1/2/3 全 0。
- 坑 1：`submit/code/check_build.sh` 不存在（planner 说有），实际在 `submit/check_build.sh`（与 `work/W24-V610-rowdma/check_build.sh` md5 相同）。
- 坑 2：`submit_gate.sh` 的 `--variant baseline` 绑定 `submit/code`；若 worker 用它「回滚」会提交 N200OPT ⇒ 12/12 Fail。必须用 `--variant W25-V620-baseline`。
- 坑 3：本候选的 pr 指纹必然已存在，`enqueue.py --predicted-pr` 零信息闸门会拒发（rc=3）；回滚通道不要带该参数。
- 复现：
  `cd /home/wzh/go/cannjudge/eigh && md5sum submit/code/op_*/*.h submit/code/op_kernel/linalg_eigh.cpp work/.../variants/W25-V620-baseline/op_*/*`
  `bash /tmp/vm3-VP-620-build/check_build.sh`（本实例未提交，未调用 submit_gate/submit3_direct）
