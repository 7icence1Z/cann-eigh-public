# W237：恢复已丢失的缩放范数修复（本地实验，不建议平台提交）

从 w234-zerosqrt 出发，仅把 w180-lapy2 中的 M1DDlapy2/M1DDlartg 两个函数移植回来。
精确零开方保护以及 n>200 早退保留。

故障插桩在 ones/rank1/clust8 n=64 上捕获：旋转参数非零，平方和却下溢为零，
随后 M1DDlartg 计算 c=|f|/d 时除零。缩放比值避免这个算术故障。

## 实测（n=64 b=1 seed=1）

| 数据 | w234 | w237 |
|---|---|---|
| ones | λ/V 全 NaN | 全有限；正交 6.8e-7，重构相对误差 1.8e-14；参考向量逐元素仍不同 |
| rank1 | λ/V 全 NaN | 全有限；参考 V 错元素 0，正交 3.9e-6，重构 1.2e-7 |
| clust8 | 全 NaN | 仍 NaN |
| random / blockdiag / rowscale4 | 有限 | 此组对照输出指标不变 |

不能由这些合成数据证明平台 tc9 的具体崩因，更不能声称本版本超过平台 8/12。
此版本保留为诊断基础，不推荐消耗一次平台提交。

生成器：`D:/cann2026/work/w237/build_candidate.py`；首故障探针：`diagnose.py faults`。
