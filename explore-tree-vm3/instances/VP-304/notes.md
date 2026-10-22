# VP-304 notes

- 底：`work/W16-V70-normV/code`（kernel md5 `83202942a5b37746d3325166345a9bbe`）→ 变体 `work/W19-V304-mgs2/code`（md5 `a123d4b628caa4af6c2a23e65c487eae`）。
- 改法：QR 段整体替换为两遍修正 Gram-Schmidt（MGS2），回代/写回代码零改动。
- 关键坑：MGS 的剩余向量是**稠密**的（i<j 分量不为 0 且仍参与后续 dot），R 不能像 Householder 那样挤进列低位；最终方案 = AT 存完整向量、R(i,j) 暂存 AT0 列 j 的 i<n 区（残差段只用 AT0 的 i>=n）、C=Q^T b 暂存 ubSol 后 QR 结束回填 BT。前两版（R 挤列低位 / dot 跳 i<j）b4 直接 1.8e+02、1.4e+02 全错。
- 构建/运行：`bash tools/build_variant.sh <code-dir> VP-304 [--build-only|--m=.. --n=..]`；产物落 `/tmp/vm3-VP-304-build`。
- 结果：b4 `8.349e-06`（V70 `3.408e-05`，**4.08x 改善**）；n64 b1 `6.449e-04`（V70 `3.199e-04`，**2.02x 变差**）；n128 b1 `9.098e-05`（V70 `2.021e-04`，**2.22x 改善**）。
- 判定 **FAIL**（J3：两档中 n64 变差）。时间 MGS2/V70 = 1.22x / 1.58x / 1.60x。
- 未跑：c11 代理形状（200x200 k=4 batch=3），预算耗尽；J5 只能给方向性结论。复现命令与原始输出见 `evidence/*.log`。
