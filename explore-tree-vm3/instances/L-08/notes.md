# L-08 notes · ubC 复用脏值与 bank 冲突

**怎么测**：不做肉眼评审。① `check_ubC_dataflow.py` 按源码 `// ---------- N)` 段注释切段，枚举 ubC 全部读写语句、
用词边界 `\bubC\b` 排除 `ubCol`、回溯所在 `for` 得到下标区间，输出 `judge1_pass/judge2_pass` 布尔量；
② 用 `tikicpulib` CPU 功能仿真跑真 kernel（fp64 golden，判据 1e-4+1e-4|want|），对 base / noclear（删清零）/
dirty1e3（删清零+1e3 脏值）三变体做因果对照，shape=G1(32,16,4,1)。

**结果**：base PASS（sol 3.298e-06 / res 1.718e-07 / bad_res=0）；noclear FAIL（bad_res=4, res 1.038e+01）；
dirty1e3 FAIL（bad_res=4, res 1.071e+07）；三者 sol 完全相同。⇒ 清零是载荷性的且源码里确实有（L292-293、L295-297），
residuals 段读 ubC 的下界是 n，与 QR 段 i<n 残留不相交 ⇒ **假设证伪，verdict=FAIL**。

**坑**：
1. `ubC` 是 `ubCol` 的前缀，正则必须用 `\bubC\b`，否则 S3/S4 的首访问会被误判成 ubCol 的 DMA（首版即踩到，judge1 假 false）。
2. 读点必须按**访问**计数而不是按行：`ubC.SetValue(i, ubC.GetValue(i) + ...)` 同一行既 GET 又 SET，
   首版按行取单一 kind 把 L206/L229/L305 的读点吞掉了（读点 8→5），会漏判判据 2。修好后 8 个读点全部 dep_prev=false。
2. harness 对 NaN 的比较恒 false：注入 1e30 → 平方溢出 inf → `tsum_add` 出 NaN → 显示 res_worst_rel=0.0/bad_res=0 的**假 PASS**；
   换有限脏值 1e3 才得到可判定的 FAIL。这类盲区必须避开，否则"没报错"会被误读成"没问题"。
3. 编译约 40s/变体，构建目录必须每变体独立（`--out`），共用会串配置。

**复现**：
```bash
S=/tmp/vm3-L-08/lstsq; cp -r /home/wzh/go/cannjudge/lstsq/{submit,local} $S/
python3 instances/L-08/evidence/check_ubC_dataflow.py --src $S/submit/code/op_kernel/linalg_lstsq.cpp --json-out /tmp/vm3-L-08/df.json
bash /tmp/vm3-L-08/run_variant.sh --label base-G1     --kernel /tmp/vm3-L-08/variants/linalg_lstsq.base.cpp     --m=32 --n=16 --k=4 --batch=1
bash /tmp/vm3-L-08/run_variant.sh --label noclear-G1  --kernel /tmp/vm3-L-08/variants/linalg_lstsq.noclear.cpp  --m=32 --n=16 --k=4 --batch=1
bash /tmp/vm3-L-08/run_variant.sh --label dirty1e3-G1 --kernel /tmp/vm3-L-08/variants/linalg_lstsq.dirty1e3.cpp --m=32 --n=16 --k=4 --batch=1
```
（变体由 `make_variants.py` 生成；dirty1e3 = dirty 的 1e30→1e3，见 evidence/variants/）
