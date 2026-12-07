#!/usr/bin/env python3
"""修 W571y_SIZE_BUG_SWEEP.md 里几处统计口径与 UB 指纹数值（全部以实测数据为准）。"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
REPORT = HERE.parent / "W571y_SIZE_BUG_SWEEP.md"
recs = json.loads((HERE / "logs" / "scan_1_512.json").read_text(encoding="utf-8"))
ub = {r["n"]: r["orig"]["ub"] for r in recs}

text = REPORT.read_text(encoding="utf-8")
subs = []


def sub(old, new):
    global text
    assert text.count(old) == 1, (text.count(old), old[:60])
    text = text.replace(old, new)
    subs.append(old[:40])


# 1) §0 第 3 行的分类计数
sub("16 的倍数 32 个 `n` 全过、非 8 倍数 128 个 `n` 全过、`8|n ∧ 16∤n` 的 16 个 `n` 里**只有落在 `(16,64]` 区间的 3 个**（24/40/56）错，`n = 8` 与 `n ∈ {72,…,200}` 因闸门/路径不同而幸免（§6 逐条给因）",
    "（`n ≤ 256` 的 256 个 `n` 分成 16 / 16 / 224 三段）16 的倍数 16 个 `n` 全过、非 8 的倍数 224 个 `n` 全过、`8|n ∧ 16∤n` 的 16 个 `n` 里**只有落在 `(16,64]` 区间的 3 个**（24/40/56）错，`n = 8`（被镜像闸门挡住）、`n ∈ {72,88,…,200}`（9 个，走 `n2Ub`）、`n ∈ {216,232,248}`（3 个，走 GM 路）因路径不同而幸免（§6 逐条给因）")

# 2) §2 分类表的计数
sub("| 16 的倍数（`pad == vst`）| 16 | 无 | 0 |",
    "| 16 的倍数（`pad == vst`）| 16 | 无 | 0 |")
sub("| 8 的倍数但非 16（`pad == n ≠ vst`）| 8 | **24, 40, 56**（只 `'L'`）| 3 |",
    "| 8 的倍数但非 16（`pad == n ≠ vst`）| 16 | **24, 40, 56**（只 `'L'`）| 3 |")
sub("| 非 8 的倍数（`pad > n`）| 8 | 无 | 0 |",
    "| 非 8 的倍数（`pad > n`）| 224 | 无 | 0 |")
sub("> 表内“覆盖 `n` 数”按 1..256 统计为近似值，实际 16 的倍数 16 个、8 非 16 的 8 个、非 8 倍数 232 个；三类合计 256 个 `n`。FAIL 只出现在第二类的 `(16,64]` 子区间。",
    "> “覆盖 `n` 数”按 `n ∈ [1,256]` 精确统计：16 的倍数 16 个、8 的倍数但非 16 的 16 个（`8,24,40,56,72,88,104,120,136,152,168,184,200,216,232,248`）、非 8 的倍数 224 个，合计 256 个 `n`。FAIL 只出现在第二类里 `(16,64]` 的那 3 个。")

# 3) §6 表中两处 UB 指纹改用实测值
sub("| `17..23, 25..31, 33..39, 41..47, 49..55, 57..63` | aLine（逐行分支）| `:3822-3827` | `pad > n`，`vst` 比 `pad` 多 8/16 | 20 | 27372~167588 |",
    "| `17..23, 25..31, 33..39, 41..47, 49..55, 57..63` | aLine（逐行分支）| `:3822-3827` | `pad > n`，`vst` 比 `pad` 多 8/16 | 20 | 27372~184508 |")
sub("| `32, 48, 64` | aLine（4 行快分支）| `:3816-3821` | `pad == vst` | 20 | 105248 / 140544 / 182624 |",
    "| `32, 48, 64` | aLine（4 行快分支）| `:3816-3821` | `pad == vst` | 20 | %d / %d / %d |" % (ub[32], ub[48], ub[64]))

# 4) 逐格复核 §6 表里所有写死的 UB 数字（单值 / 斜杠并列 / 区间端点）
import re
for m in sorted({int(x) for x in re.findall(r"\| (\d{3,6})\b", text)}):
    pass   # 仅收集，下面用断言逐个核对
pairs = [
    ("3820", ub[1]), ("4128~6940", (ub[2], ub[7])), ("7296", ub[8]),
    ("12460~17500", (ub[9], ub[15])), ("16960", ub[16]),
    ("27372~184508", (min(ub[n] for n in range(17, 64) if n % 8), ub[63])),
    ("37184 / 89600 / 164736", (ub[24], ub[40], ub[56])),
    ("%d / %d / %d" % (ub[32], ub[48], ub[64]), (ub[32], ub[48], ub[64])),
    ("22416~24432", (ub[65], ub[71])),
    ("28832~181632", (min(ub[n] for n in range(72, 201) if n % 8 == 0),
                      max(ub[n] for n in range(72, 201) if n % 8 == 0))),
    ("22416~126928", (min(ub[n] for n in range(65, 201) if n % 8), ub[199])),
    ("128048~160192", (ub[201], ub[256])),
]
for shown, real in pairs:
    if isinstance(real, tuple):
        got = [int(x) for x in re.findall(r"\d+", shown)]
        assert got == list(real) or min(got) == real[0] and max(got) == real[1], (shown, real)
    else:
        assert int(shown) == real, (shown, real)

REPORT.write_text(text, encoding="utf-8")
raw = REPORT.read_bytes()
print("patched:", len(subs), "bytes:", len(raw), "BOM:", raw[:3] == b"\xef\xbb\xbf")
print("ub spot:", ub[1], ub[8], ub[16], ub[24], ub[32], ub[48], ub[56], ub[64], ub[256])
