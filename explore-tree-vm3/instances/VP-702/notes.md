# VP-702 · A2 只去加法补偿（tsum_add→纯 f32，tsum_mul 留 Dekker）

**怎么测**：基线 `work/W32-V712-nonzero-clear/code` → `cp -r` 到 `work/W34-VP-702-de-2f-add-only/code`，
只把 `op_kernel/linalg_lstsq.cpp` 的 `tsum_add` 体（TwoSum 4 行）换成 `sum += x; comp = 0.0f;`（不加注释，保持最小 diff，便于与 VP-701 做 cmp）。
diff 后单文件单 hunk；两 shape 用 `tools/build_variant.sh` 跑 cpu_sim；另跑基线 W32-V712 与 VP-701 作对照。

**复现**：
```
bash tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-702-de-2f-add-only/code VP-702 --m=64 --n=16 --k=1 --batch=1 --cores=1
bash tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-702-de-2f-add-only/code VP-702 --m=64 --n=64 --k=8 --batch=1 --cores=1
python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py /home/wzh/go/cannjudge/lstsq/work/W34-VP-702-de-2f-add-only/code
bash tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-702-de-2f-add-only/code VP-702 --build-only
```

**结果**：两 shape 全 PASS、bad_sol=0/bad_res=0；sol margin 0.007（基线 0.005）与 0.101（基线 0.207）。
**关键发现**：VP-701（全去 two-float）与 VP-702 的 `[result]` 行逐字节相同 ⇒ tsum_mul 的 Dekker 残差 e
最终经 `sqrt(ss+ssC)` / `w=tau*(w+wC)` / `ss+ssC` 的 f32 回加被舍去，在这条 lstsq 累加路径上不起作用。

**坑**：`build_variant.sh --build-only` 实际编译 tikicpulib CPU 仿真工程（g++），不是 ccec 真机编译；tools//gate/ 下无 REAL_RC 包装脚本，故以脚本退出码 0 作 REAL_RC=0 证据。
本地 golden 是主机 fp64 Householder QR，不是"纯 f32 golden"，所以"nk-1 是否命中平台 golden"必须平台回测。
并行跑对照时用不同 VP 标签（VP-702B / VP-702X），否则会共用 `/tmp/vm3-$VP-build.sh` 互相覆盖。
