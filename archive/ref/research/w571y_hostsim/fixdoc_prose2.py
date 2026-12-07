#!/usr/bin/env python3
import io

MD = r"D:\cann2026\ref\research\W571y_OPTION_B_VERIFY.md"
t = io.open(MD, encoding="utf-8").read()


def sub(old, new, expect=1):
    global t
    c = t.count(old)
    assert c == expect, (old[:50], c, expect)
    t = t.replace(old, new)


sub("""在本就分离良好的谱上能拿到更"整齐"的向量。仍在阈值 1/10 以下。""",
    """在本就分离良好的谱上能拿到更"整齐"的向量。n ≤ 64 内 B 的最大占用率是 **0.1014**（n=64 cluster），即阈值的 **10.1%**；整个 60 格的最大占用率是 **0.3245**（n=200，两变体相同）。""")

sub("""- 在**塌缩谱**上（§5），两者差 1.4 万倍。所以 B 的价值不是"整体更好"，而是**把最坏情况从 1.4e4 压到 0.11**。""",
    """- 在**塌缩谱**上（§5），orig 的占用率冲到阈值的 **1.414e4 倍**，B 只有 **0.105** —— 相差 **1.35e5 倍**。所以 B 的价值不是"整体更好"，而是**把最坏情况从阈值的 1.4 万倍压到 0.1 倍**。""")

sub("""两个口径**结论相反**：语句计数说 B 贵 2.2~2.5 倍（est 3.1~4.2 倍），hostsim 墙钟说 B 快 250~900 倍。""",
    """两个口径**结论相反**：语句计数说 B 贵 2.0~2.5 倍（est 2.9~4.2 倍），hostsim 墙钟说 B 快 200~900 倍。""")

sub("""模拟器照 `np` 收费 ⇒ 墙钟被 aLine 严重放大（n=64 单次 1.54 s）。""",
    """模拟器照 `np` 收费 ⇒ 墙钟被 aLine 严重放大（n=64 单次最长 **1.62 s**，n=15 是 25~46 ms）。""")

io.open(MD, "w", encoding="utf-8", newline="\n").write(t)
print("ok", len(t.encode("utf-8")))
