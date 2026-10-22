# VP-803 · W35-ULP · nk-1 位模式 +2 ULP

## 怎么测
1. `cp -r work/W32-V712-nonzero-clear/code work/W35-VP-803-ulpp2/code`（md5 一致确认起点）。
2. 在 `op_kernel/linalg_lstsq.cpp` 反缩放 `for(i<mN)` 之后、写 GM `DataCopyPad` 之前插入 7 行：取 `__i=mN*mK-1`，`|v|!=0` 时 `__cv.u += 2u`，并用 **全局 `printf`** 打印 `i/old_bits/new_bits/old/new/delta`。
3. 两 shape：`bash ~/go/verimode3/tools/build_variant.sh .../W35-VP-803-ulpp2/code VP-803 --m=64 --n=16 --k=1` 与 `--m=64 --n=64 --k=8`，各自 `rc=$?` 单独取（不经管道）。

## 坑
- `AscendC::PRINTF` 在 CPU 仿真下是 no-op，必须用全局 `printf` 才拿得到 bits。
- `rc` 必须从 `$?` 取，`| tee`/`| tail` 会吞掉真实退出码。
- 任务书给的展开代码块（约 16 行）会突破“diff ≤8 行”，改写成 7 行紧凑块（与 VP-801 同款）。
- 写入根限制：`edit_file` 不能写 `cannjudge/work/...`，需用 bash（`cp`/内联 python）改变体目录。
- 本地容差 1e-4 ≫ 2ULP，c0 pr 必为 1.0，**不能**用作真机方向的证据。

## 结果
- 64x16x1：i=15 `0x41E4EE54 → 0x41E4EE56`，delta=3.81469727e-06 = 2×2^-19，`[summary] PASS`。
- 64x64x8：i=511 `0x427AEC5B → 0x427AEC5D`，delta=7.62939453e-06 = 2×2^-18，`[summary] PASS`。
- diff：单 hunk `@@ -404,6 +404,13 @@`，+7/-0。

## 复现
```
bash ~/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W35-VP-803-ulpp2/code VP-803 --m=64 --n=16 --k=1
bash ~/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W35-VP-803-ulpp2/code VP-803 --m=64 --n=64 --k=8
```
