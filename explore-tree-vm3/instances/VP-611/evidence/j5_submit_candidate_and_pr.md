# J5 · submit-candidate 与期望 pr 判读表

## 候选目录（gate 可读位置，4 文件齐全）
-rw-r--r-- 1 wzh wzh   4351 Oct 20 15:44 /home/wzh/go/cannjudge/eigh/work/m4-compute-apply-20261016/cannlab-kit/variants/W25-V611-iscale/op_host/linalg_eigh.cpp
-rw-r--r-- 1 wzh wzh 168640 Oct 20 15:44 /home/wzh/go/cannjudge/eigh/work/m4-compute-apply-20261016/cannlab-kit/variants/W25-V611-iscale/op_kernel/linalg_eigh.cpp
-rw-r--r-- 1 wzh wzh    428 Oct 20 15:44 /home/wzh/go/cannjudge/eigh/work/m4-compute-apply-20261016/cannlab-kit/variants/W25-V611-iscale/op_kernel/linalg_eigh_tiling.h
-rw-r--r-- 1 wzh wzh    320 Oct 20 15:44 /home/wzh/go/cannjudge/eigh/work/m4-compute-apply-20261016/cannlab-kit/variants/W25-V611-iscale/op_kernel/tiling_key_linalg_eigh.h

```
1fb812a45f841143e64513a07735853d  /home/wzh/go/cannjudge/eigh/work/m4-compute-apply-20261016/cannlab-kit/variants/W25-V611-iscale/op_host/linalg_eigh.cpp
ddaa2b3d46a141e6aaae0b183c08f717  /home/wzh/go/cannjudge/eigh/work/m4-compute-apply-20261016/cannlab-kit/variants/W25-V611-iscale/op_kernel/linalg_eigh.cpp
ed1cec1671d6c0a717884a3cc7a71059  /home/wzh/go/cannjudge/eigh/work/m4-compute-apply-20261016/cannlab-kit/variants/W25-V611-iscale/op_kernel/linalg_eigh_tiling.h
c6c571dd0ab2d307eeca93a2df4fa32b  /home/wzh/go/cannjudge/eigh/work/m4-compute-apply-20261016/cannlab-kit/variants/W25-V611-iscale/op_kernel/tiling_key_linalg_eigh.h
```

## 期望 pr 判读表（tc4/tc10 = n=50,b=3，平台当前 pr=0.9801/0.9804）

| 候选 | 本地 5 分布反号列(9 矩阵) base→变体 | 本地平均 pr_V base→变体 | 期望 tc4 pr | 期望 tc10 pr | 提交建议 |
|---|---|---|---|---|---|
| W25-V611-iscale（f32 域适配 ISCALE） | 57→57 (diagwide)，0→0 其余 | 0.516622→0.516622 (diagwide)，其余逐位同 | 0.9801（±<1e-6，不升） | 0.9804（±<1e-6，不升） | **不提交** |
| LAPACK 原样 double 常量（仅 /tmp 对照） | 与 base 逐位相同 | 与 base 逐位相同 | 逐位不变 | 逐位不变 | **不提交** |

判读依据：
1. 本地异号率与 pr_V 在 6 位小数内完全不变（diagwide 触发 5 次 ISCALE=2 仍不变，见 j4_instrument_trigger.log）。
2. tc4/tc10 的 2% 失配在本地对应分布（pairs 近简并 / diagwide 大动态范围）上也没有被 ISCALE 改变。
3. 若强行提交，唯一可预期的平台变化是 diagwide 类病态输入上的 ~1e-6 级数值扰动（无失配率收益），并可能引入 NaN 行为差异（uniscale 1e20 双侧均 NaN）。
