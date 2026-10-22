# VP-703 notes · 去 two-float + 关 64..256 向量门控（纯标量纯 f32）

- 变体：`/home/wzh/go/cannjudge/lstsq/work/W34-VP-703-de-2f-scalar/code`，由已验证的 `W34-VP-701-de-2f-all/code`（= 基线 W32-V712 + tsum_add/tsum_mul 退回纯 f32）复制后，把门控 `if (mA >= 64u && mA < 256u)` 改成 `if (false)`，走 else 的标量 `tsum_mul` 分支。
- 单变量确认：`diff -ruN 基线 变体` 只有 `op_kernel/linalg_lstsq.cpp` 一个文件、3 个 hunk（tsum_add / tsum_mul / 门控一行），见 `evidence/diff.patch`。
- 坑 1：任务书的「第 308 行」是**基线**行号；VP-701 删掉 11 行后门控漂到 **297 行**，所以用唯一字符串锚点替换，并 `assert count==1`。
- 坑 2：`build_variant.sh --build-only` 本身**不打印** `REAL_RC`，需显式记录脚本退出码；该门禁实际是 `set -e` 下 g++ 编译 tikicpulib **CPU 仿真**工程，不是 ccec 真机编译（与 VP-702 记录一致）。
- 坑 3：所有 run 共用 `/tmp/vm3-VP-703-build`；对照组改用 `VP-703base` / `VP-703ctl` 命名空间，避免覆盖主证据产物。
- 结果：三 shape 全 `[summary] PASS`、`bad_sol=0 bad_res=0`；compliance 规则1+2=0；`REAL_RC=0`。
- 关键对照（同 harness）：64x16/64x64/128x64 的 wall_ms 在 gate-ON→gate-OFF 后为 901.5→604.4（-33%）、13177→7739（-41%）、14582→8628 ms（-41%）；精度方向不一致（+2.1x / -24% / +5%），故不支持「树形归约是精度偏差主因」，也不能据此断言与真机 scipy sgels 逐位等价。
- 复现命令：
  ```
  bash tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-703-de-2f-scalar/code VP-703 --m=64 --n=16 --k=1 --batch=1 --cores=1
  bash tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-703-de-2f-scalar/code VP-703 --m=64 --n=64 --k=8 --batch=1 --cores=1
  bash tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-703-de-2f-scalar/code VP-703 --m=128 --n=64 --k=8 --batch=1 --cores=1
  python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py /home/wzh/go/cannjudge/lstsq/work/W34-VP-703-de-2f-scalar/code
  bash tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-703-de-2f-scalar/code VP-703 --build-only
  ```
- 未做平台提交（实例纪律）；submit_variant = `W34-VP-703-de-2f-scalar`。
