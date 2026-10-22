#!/usr/bin/env python3
"""复制 V240 的 code 到 W22-V401-{a,b,c}，只改 op_kernel/linalg_lstsq.cpp 首行注释。

用法: python3 instances/VP-401/scripts/mk_variant.py
"""
import pathlib
import shutil

SRC = pathlib.Path("/home/wzh/go/cannjudge/lstsq/work/W21-V240-vecaxpy/code")
for v in ("a", "b", "c"):
    dst = pathlib.Path(f"/home/wzh/go/cannjudge/lstsq/work/W22-V401-{v}")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    shutil.copytree(SRC, dst / "code")
    p = dst / "code/op_kernel/linalg_lstsq.cpp"
    lines = p.read_text(encoding="utf-8").splitlines(True)
    assert lines[0].startswith("// Kernel侧核函数实现"), lines[0]
    lines[0] = f"// v401{v} " + lines[0][3:]
    p.write_text("".join(lines), encoding="utf-8")
    print("made", dst)
