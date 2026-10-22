# VP-104 notes · W13-V91-repeat0（同一 batch 连算两次）

- 复核方式：只读 `diff -ru submit/code work/W13-V91-repeat0/code`，唯一 hunk 在 `Process()`（单核 + `SolveOne(0)` 两次），未改 work/ 与 submit/。
- 编译：把 `build_and_run_lstsq.sh` 复制到 `/tmp/vm3-VP-104-build/` 并只改 `HERE/KERNEL_SRC/KERNEL_DIR` 三行指向变体（原脚本 KERNEL_SRC 硬编码，env 不可覆盖），`--build-only` rc=0。
- 行为：`--m=32 --n=16 --k=4 --batch=4 --cores=4` 不崩，bad_sol=192=16*4*3（恰好等于未写 batch1–3 的元素数）；batch=2 得 64、batch=1 得 0/PASS ⇒ 只写 b0 且 b0 两次计算正确。
- 坑1：脚本默认 `retries=4`，FAIL 场景会重复 4 遍并返回 rc=1；这不是崩溃，判"不崩"要看 `[result]/[summary]` 是否正常打印。
- 坑2：npuchk 本身会报 ErrorWrite2/ErrorRead2/Buffer3 噪声（基线也有）；必须跑基线对照，本次所有类别精确 2 倍、无新类别，才可判"无新增越界"。
- 复现：`LSTSQ_CPU_SIM_OUT=/tmp/vm3-VP-104-build/out VM3_VP=VP-104 bash /tmp/vm3-VP-104-build/build_and_run_lstsq.sh --m=32 --n=16 --k=4 --batch=4 --cores=4`
- 判读（真机）：pr=1/batch ⇒ 重复无害（状态残留否证）；pr=0 ⇒ 跨调用状态残留；RE/TLE ⇒ 重复进入不安全，不可用 pr 判读。
