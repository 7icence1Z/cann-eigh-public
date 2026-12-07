#!/usr/bin/env python3
import io

MD = r"D:\cann2026\ref\research\W571y_OPTION_B_VERIFY.md"
t = io.open(MD, encoding="utf-8").read()


def sub(old, new, expect=1):
    global t
    c = t.count(old)
    assert c == expect, (old[:50], c, expect)
    t = t.replace(old, new)


sub("""（n=64 上限 0.0602 → 0.1014，仍是阈值的 1/10）""",
    """（n=64 上限 0.0602 → 0.1014，即阈值的 10.1%）""")

sub("""选 B 是以 n≤64 的 2.2~2.5 倍语句数换"彻底不走逆迭代"。""",
    """选 B 是以 n≤64 的 2.0~2.5 倍语句数换"彻底不走逆迭代"。""")

sub("""（aLine 的 UB 预算 `M1DALineFloats` 是被 `:7233` 的 `smFloats` 三元表达式选中的，只有 `aLine` 为真才会走 182 KB 那一支）""",
    """（`M1DALineFloats` 是被 `:7233` 的 `smFloats` 三元表达式选中的，只有 `aLine` 为真才会选它 —— n=64 时那是 163 104 B 对 50 944 B）""")

io.open(MD, "w", encoding="utf-8", newline="\n").write(t)
print("ok", len(t.encode("utf-8")))
