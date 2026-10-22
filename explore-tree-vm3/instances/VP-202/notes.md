# VP-202 notes（V74-iterrefine：一次迭代精化）

- 怎么测：`cp -a W16-V70-normV/code W17-V74-iterrefine/code`，只改 `op_kernel/linalg_lstsq.cpp`——把 QR/回代各封装为 lambda，第一遍回代落 x1，随后用只读副本 AT0/BT0 逐列算 `r=b-A*x1` 写回 btBase，再 `AT<-AT0`、重跑 QR+回代得 δ，`x=x1+δ` 覆盖写 solution（AT0/BT0 全程只读）。
- 复现：`bash tools/build_variant.sh <dir> VP-202 --build-only`；`--m=32 --n=16 --k=4 --batch=4 --cores=4`；`--m=128 --n=64 --k=4 --batch=1 --cores=1`；`--m=256 --n=128 --k=4 --batch=1 --cores=1`（V70 基线同命令，VP id 用 `VP-202-base*`）。
- 结果：J1/J2/J3 过；J4 不过——n64: 3.199e-04→1.411e-03（4.41x 恶化），n128: 2.021e-04→1.836e-04（0.908x，远未到 0.6x）。wall_ms 倍数 1.56–1.79x。
- 坑（关键）：一开始怀疑 kernel 实现有 bug，于是用 C++ 逐元素复刻同算法（`evidence/diag_sim.cpp`）——基线/变体 worst_rel 与仿真逐位吻合（3.1995e-04 / 1.4106e-03），证明不是实现错，是 f32 残差相消：`||r||=9.16 vs ||b||=12.4`，解出的 `||δ||=1.3e-4` 远小于 x1 真误差（~0.09），δ 基本是残差舍入噪声；补偿求和算 r 也只把 4.41x 降到 1.26x，仍恶化。
- 判读：一次 f32 迭代精化不能修正该误差（转 VP-209 毒值侧信道/更高精度残差路线），不要在本方向继续加精化轮次。
- 备注：仿真 wall_ms 非真机性能，最长单次 28.3s，无超时风险。
