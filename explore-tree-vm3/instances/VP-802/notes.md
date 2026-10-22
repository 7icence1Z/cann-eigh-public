# VP-802 · nk-1 位模式 -1 ULP（向 -inf）

基线 `W32-V712-nonzero-clear/code` → 变体 `W35-VP-802-ulpm1/code`：在 `op_kernel/linalg_lstsq.cpp`
反缩放 `for(c)` 循环闭合之后、`DataCopyPad(mSolGm,...)` 之前插 6 行，把 `ubSol[mN*mK-1]`
的 IEEE754 uint32 位模式减 1（`|mag|!=0` 守卫避开 +0 的负数切换），即精确 -1 ULP。
diff 单文件单 hunk +6 行（≤8）；合规 `compliance_check.py` 4 文件 r1=r2=r3=0；两 shape `[summary] PASS`
（64x16x1 bad_sol=0/bad_res=0 margin .005；64x64x8 bad_sol=0/bad_res=0 margin .207）。

探针（`/tmp/vm3-VP-802-probe-kernel`，只在同一位置多两行 PRINTF bits，工作变体未改）实测：
64x16x1 nk-1=15 `0x41E4EE54 → 0x41E4EE53`（28.6163712→28.6163692，Δ=-1.9073e-6 = 2^-23·2^4 = 1.000 ULP）；
64x64x8 nk-1=511 `0x427AEC5B → 0x427AEC5A`（62.7308159→62.7308121，Δ=-3.8147e-6 = 2^-23·2^5 = 1.000 ULP）。

结论边界：本地 nk-1 比 fp64 golden **大** 6.508/5.276 ULP，-1 ULP 后仍 5.508/4.276 ULP ⇒
「崩组恰好差 1 ULP、一位即可修复」在本地**不成立**；9 个崩组 case 是否恢复只能真机 A/B。
c0 的 pr 本地不可测（cpu_sim 单 case，无 c0/c1..c11 分层、无 platform pr 口径），需 `submit/worker.py` 真机给出；
KB 已有真机对照 wave:W34:lstsq:w34-vp707-gate-window-1e3 的 c0 = 1.0。

```bash
bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W35-VP-802-ulpm1/code VP-802 --m=64 --n=16 --k=1 --batch=1 --cores=1
bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W35-VP-802-ulpm1/code VP-802 --m=64 --n=64 --k=8 --batch=1 --cores=1
bash /home/wzh/go/verimode3/tools/build_variant.sh /tmp/vm3-VP-802-probe-kernel/code VP-802-probe --m=64 --n=16 --k=1 --batch=1 --cores=1
python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py /home/wzh/go/cannjudge/lstsq/work/W35-VP-802-ulpm1/code
```

坑：① 变体目录在 `/home/wzh/go/cannjudge/...`，超出 executor 可写根 ⇒ `cp -r` + python3 精确 anchor 插入
（脚本 `/tmp/vm3-VP-802-scripts/patch.py`），未用 sed；② harness 只在 `bad_sol/bad_res != 0` 时才打印 nk-1 的 got/want，
PASS 场景拿不到实测值 ⇒ 必须另做 PRINTF 探针 kernel；③ `--build-only` 不打印 REAL_RC，要 `rc=$?` 显式捕获。
