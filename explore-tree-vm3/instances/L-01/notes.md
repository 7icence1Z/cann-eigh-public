# L-01 · residuals 写 GM 的 32B 对齐（W6 / lstsq 507035）

- 怎么测：`cp -r cannjudge/lstsq/{submit,local} /tmp/vm3-L-01/lstsq`；`grep -n mResGm` 得唯一写 `mResGm[(uint64_t)b*mK+(uint32_t)c]`（L321，元素偏移 ⇒ 字节 `4*(b*k+c)`）；`python3 evidence/offtab_L01.py` 列 k=1/2/4/8/16/64 × b 的 `%32`（k=4 八项七项非对齐）。
- 修法：新增 `tRes/ubRes`（`alignUp8(mK)*4+32B`）作连续组装区，c 循环内只 `ubRes.SetValue(c, ss+ssC)`，循环后单次 `DataCopyPad(mResGm[b*mK], ubRes, (1,mK*4B,0,0,0))`（evidence/kernel_fix.diff，L57/L66/L74/L322/L329）。
- 验证：`LSTSQ_CPU_SIM_OUT=/tmp/vm3-L-01/simfix bash local/cpu_sim/build_and_run_lstsq.sh --m=32 --n=16 --k=4` ⇒ `res_worst_rel=1.718e-07 bad_res=0 => PASS`；`--batch=4 --cores=4` 亦 PASS。
- 坑 1：不能复用 `ubV`（`tV` 仅 `mMp` floats，k=64 越界），必须独立 buffer；`--k=64` FAIL 是既有 `tRow` 分配缺陷，基线同样 FAIL。
- 坑 2：CPU 仿真不校验 GM 对齐，**未修基线同样 PASS**，故仿真 PASS 只证功能不回归。
- 坑 3：修法只在 `(b*k)%8==0` 时对齐；k=4/b=1 起点 16B 仍非对齐，完整解需 32B 块集中写（staging+SyncAll 或 atomic-add），未验证。
- 结论：判据 1/2/3/4 全满足；但"非对齐 ⇒ 507035"无真机证据，且 SDK `DataCopyPadUB2GMImpl` 只断言 UB src 32B、GM dst 无断言 ⇒ `INCONCLUSIVE`。
- 复现：`S=/tmp/vm3-L-01/lstsq; rm -rf /tmp/vm3-L-01; mkdir -p $S; cp -r /home/wzh/go/cannjudge/lstsq/{submit,local} $S/`，然后按上面两条命令跑（修法前先应用 `evidence/kernel_fix.diff`）。
