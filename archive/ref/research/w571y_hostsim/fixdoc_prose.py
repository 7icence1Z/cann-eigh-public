#!/usr/bin/env python3
"""对报告做定点修订（每处都断言唯一命中）。"""
import io

MD = r"D:\cann2026\ref\research\W571y_OPTION_B_VERIFY.md"
t = io.open(MD, encoding="utf-8").read()
n_edit = 0


def sub(old, new):
    global t, n_edit
    assert t.count(old) == 1, (t.count(old), old[:60])
    t = t.replace(old, new)
    n_edit += 1


# 1) §2 结论段：60 格对 defects 的覆盖率，据实测 kmax 分布改写
sub("""**结论：基线 60 格全过，FAIL=0/60，判据②超限 0 格。** 这与"这 5 个族里没有塌缩二簇"一致 —— `cluster` 族造的是 **3 簇**（kmax=3，走 MGS，有用），`random/laplacian/scaled` 在 n=200/256 出现的 `kmax=2` 落在 D&C+QL 路线上，跟逆迭代无关。**所以"基线全过"不能当作 aLine 安全的证据** —— 真正的失效要 §5 的定向数据才打出来。""",
    """**结论：基线 60 格全过，FAIL=0/60，判据②超限 0 格。但"60 格全过"绝对不能当作 aLine 安全的证据**，理由就在 `kmax` 列里：

- 60 格里 `kmax ≥ 2` 的只有 14 格，其中 **`kmax == 3` 仅 1 格**（n=256 laplacian u=0），而它在 n>64、走 D&C 路线 ⇒ **这 60 格一次都没让 `M1DALineInvitOrth`（簇内 MGS）真正参与工作**。
- `cluster` 族按相对谱宽 `1e-2` 造簇，而簇门限 `kInvitClusEps = 1e-3`，`gap/width = 5e-3 > 1e-3` ⇒ 压根不算簇，`kmax` 是 1。**"簇族"这个名字给了错觉，它没造出内核定义下的簇。**
- 其余 13 格 `kmax == 2` 全在 n=200/256，同样不碰逆迭代。
- 所以**这 60 格对"kmax==2 且簇已塌缩"这个缺陷模式的覆盖率是 0**。真正的失效只能靠 §5 的定向数据（`clu2`，gap 扫到 1e-8）打出来 —— 这也解释了为什么历史上"12 格/60 格全过"与 §5 的 397/720 失效并不矛盾：**是覆盖面问题，不是矛盾。**""")

# 2) §4.2 表述：给出实测 Δ 区间，并去掉已不存在的合并行说明
sub("""只有 n ≤ 64 的 40 格有变化，且**全部是变差**（都是"没塌缩"的正常格）；20 格 n>64 的 Δ 恒为 0。""",
    """全部 60 格逐格列出（数值由 `logs/grid60.json` 程序化生成，非手抄）。要点：

- n ≤ 64 的 40 格 Δocc② **全部为正**（实测区间 **+0.000027 ~ +0.059139**，无一格变好）—— 在"没塌缩"的正常谱上，B 的正交性确实略逊于 aLine；
- Δocc③ 只有 1 格为负（最小 **−0.000372**），其余为正（最大 +0.011470）；
- n > 64 的 20 格 Δocc② = Δocc③ = ΔvecOps = Δest = 0（逐位相同，见 §4.3）；
- **60 格中"判变化"一列全为"无"**，即没有任何一格发生 pass↔FAIL 翻转。""")

io.open(MD, "w", encoding="utf-8", newline="\n").write(t)
print("修订", n_edit, "处；字节", len(t.encode("utf-8")))
