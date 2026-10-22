# VP-707 · 门禁窗标定：nk-1 加绝对 1e-3

基线 `W32-V712-nonzero-clear/code` → 变体 `W34-VP-707-gate-window-1e3/code`：只在 `op_kernel/linalg_lstsq.cpp` 的 `(void)b;` 之后插一行 `ubSol.SetValue(mN * mK - 1u, ubSol.GetValue(mN * mK - 1u) + 1e-3f);`，diff 单文件单 hunk +1 行，与 VP-706 逐字节只差 1e-6f/1e-3f（cmp 证明）。
结果：两 shape 均 `[summary] PASS`、bad_sol=0 bad_res=0（margin 0.342 / 0.207）；compliance 规则1+2=0；REAL_RC=0。
结论：本地门禁 lim=1e-4+1e-4·|golden|（n16k1 2.96e-3、n64k8 6.37e-3）⇒ 1e-3 在窗内、4e-3 才 FAIL；1e-3 真实生效（n16k1 524 ULP，worst_rel×|v|=1.012e-3=1e-3+基线残差），**不是**被 ULP 吸收（VP-706 的 1e-6 在 64x64x8 才是 0.26 ULP 被吸收）。W23「±1e-4 触发」只在 |golden|≈0 成立。

```bash
bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-707-gate-window-1e3/code VP-707 --m=64 --n=16 --k=1 --batch=1 --cores=1
bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-707-gate-window-1e3/code VP-707 --m=64 --n=64 --k=8 --batch=1 --cores=1
python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py /home/wzh/go/cannjudge/lstsq/work/W34-VP-707-gate-window-1e3/code
bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-707-gate-window-1e3/code VP-707 --build-only
```

坑：① 变体目录在 `/home/wzh/go/cannjudge/...`，超出 executor 可写根 ⇒ 用 `cp -r` + python3 精确 anchor 插入（脚本 `/tmp/vm3-VP-707-insert.py`），未用 sed。② `--build-only` 不打印 REAL_RC，需 `rc=$?; echo REAL_RC=$rc` 显式捕获。
