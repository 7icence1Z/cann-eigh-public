# W25-V612-repro · eigh n=50 反号独立复现（VP-612）

结论：**FAIL** —— 平台口径 uplo=0 下无法用「f32 输入 + 大动态范围/近简并」复现 tc4 的 2% 反号。

## 文件
- `sim_main_vp612.patch.diff`：在**仓库共享 sim_main.cpp 的 /tmp 副本**上追加 5 个生成器的 patch
  （diag_range / repeat_eig / sign_conv / pos_mat / offdiag_dom）。仓库原文件未被修改：
  md5(work/dstedc/sim/sim_main.cpp) = 39fa248efb5009a60d4e62bb63712718（与改动前副本一致）。
- `build_tmp.sh`：用 /tmp 副本 sim_main.cpp 编译到 /tmp/vm3-VP-612-sim/build_tmp/app（不改仓库）。
- `report.py`：单次输出统计（反号列/反号元素/pr_V/λ_relmax/NaN）。
- `summarize.py`：**严格口径**统计 —— real_flip 需「整列有限 & |dot|>0.99 & dot<0 & n_mism==n」，
  另分 near_flip / mixed(|dot|<0.9) / nan_col / contam(|dot|>1.5, 读到 1e30 污染值)。
- `sweep.py`：12 族 ×3 seed（uplo=0）+ 3 族 uplo=1 对照。
- `scan2.py`：22 组参数配置（极值动态范围 / 更小 gap / 重复特征值 / clustered scale）×2 seed。
- `sweep4.py`：log 谱 3 配置 ×12 seed（排除抽样偏差）。
- `diag_uplo1.py` / `diag_hit.py`：诊断反号性质（是否纯符号、是否 NaN 伪影）。

## 复现
```bash
source /home/wzh/go/ascend/cann/set_env.sh; export PYTHONPATH=/home/wzh/go/pylibs
bash /tmp/vm3-VP-612-sim/build_tmp.sh                     # 编译扩展版
cd /tmp/vm3-VP-612-sim && python3 sweep.py                # J1/J2 12 族 ×3 seed
python3 scan2.py && python3 sweep4.py                      # 参数/种子扩展
python3 summarize.py "/tmp/vm3-VP-612-sim/outs/*.txt"      # 严格口径汇总
```

## 关键数值
- uplo=0：108 次运行中 realflip=0 有 100 次、realflip=1/150（0.67%）8 次，**无一次 ≥1%**。
  那 8 次全在 log 谱（mingap_rel ≤ 5e-11）且伴 8~17 列 NaN、pr_V 0.88~0.94。
- 无 NaN 的 6 族（lcg / randn / widespec / pairs-gap1e-7 / diag_range-lin-1e-6..1e6 / sign_conv）反号恒 0/150，pr_V=1.000000。
- uplo=1：realflip 25~42/150 = 16.7%~28.0%，元素反号 45.8%~55.0%，但 |dot|=1.000、VᵀV-I≤3.3e-8、resid≤1.9e-7 ⇒ 纯符号约定差。
- NaN 族（复测 VP-606 已排除方向）：nearmerge(gap=1e-7,g=8) / clustered / repeat_eig(k=3) / pairs(n=12) → 150/150 列 NaN，pr_V≈0。
