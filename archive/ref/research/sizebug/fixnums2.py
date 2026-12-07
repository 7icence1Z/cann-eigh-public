#!/usr/bin/env python3
"""把 B3/B5 两处极值改成实测值（audit.py 已逐条核对）。"""
import pathlib

REPORT = pathlib.Path(__file__).resolve().parent.parent / "W571y_SIZE_BUG_SWEEP.md"
t = REPORT.read_text(encoding="utf-8")


def sub(old, new):
    global t
    assert t.count(old) == 1, (t.count(old), old[:50])
    t = t.replace(old, new)


sub("`n = 65..71` 两种 `uplo` 全 PASS，最坏占用 ① 0.0136（`n=65`）/ ② 0.0864 / ③ 0.0131，离门限 10 倍以上。",
    "`n = 65..71` 两种 `uplo` 全 PASS，最坏占用 ① 0.0168（`n=70`）/ ② 0.0927（`n=70`）/ ③ 0.0136（`n=66`），离门限至少 10.8 倍。")
sub("最坏 ② 0.222（`n=256`）、最坏 ③ 0.0156、最坏 ① 0.0254，余量 4.5×~64×。",
    "最坏 ① 0.0329、最坏 ② 0.222（`n=256`）、最坏 ③ 0.0156，余量 4.5×（②）~64×（③）。")
REPORT.write_text(t, encoding="utf-8")
raw = REPORT.read_bytes()
print("bytes:", len(raw), "BOM:", raw[:3] == b"\xef\xbb\xbf", "lines:", t.count("\n") + 1)
