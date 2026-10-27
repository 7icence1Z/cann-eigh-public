> 更新：W287已完成真机12个自建样例验证，全部通过；平台仍待用户验证，best仍为W279。见W287文档。

# W286：n256 float32 QL 与向量重放

W286只把 **n=256** 的三对角特征值/向量阶段改为float32隐式QL。QL按时间顺序记录相邻旋转到已有QL和TMP GM区，再在UB内按128列tile重放，每个旋转作用于5个向量运算。非有限、旋转容量不足或64步/特征值不收敛时，恢复已备份的DB/EB并回退D&C；n≤200仍走原路径。特征值后处理保留Householder与W282小λRayleigh修正。

**状态：已知反例，不是候选提交；当前best仍为W279 (`eigh/best-submit-10of12/`)。没有平台提交。** 8组标准n256本地对照通过，但合法perturbed hypercube最低λ在L/U两种UPLO均失败。12组自建NPU样例中10组通过、两组perturbed失败；通过其它样例不构成隐藏平台通过保证。W287的残差向量修正仍在验证中，不在此提升状态。

复现材料、逐样例自建NPU与本地结果、失败归因和后续处置见[W286 float32 QL向量重放与精度反例](../../../docs/W286-f32QL向量重放与精度反例-20261026.md)。设备包为`upload/w286-ql/result.tar.gz`，汇总为`work/w264/w286-ql-analysis.json`；本地结果见`work/w283/port-validation.json`和`work/w283/ql_regression_diagnosis.json`。

QL改变特征向量的数值和符号轨迹。无符号对齐的λ、正交、重构本地检查不能证明平台使用的特征向量比较也会通过；目前没有完整平台验收证据。n256耗时约108–123ms，batch64约260ms，仍未达到每个case低于100ms的目标。
