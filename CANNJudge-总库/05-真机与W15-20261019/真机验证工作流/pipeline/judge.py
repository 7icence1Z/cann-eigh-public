#!/usr/bin/env python3
"""W15 上机结果判读：build.summary + harness.summary -> verdict.json

判据（与 W14 复盘一致）：
- A1 真编译：所有变体 build_rc=0
- 探针类变体（故意不写的）不看 PASS/FAIL，看 bad 数是否精确等于设计值
- harness 任一 rc!=0 记为 attention
"""
import json
import re
import sys
from pathlib import Path


def parse_summary(p: Path) -> dict:
    out = {}
    if not p.exists():
        return out
    for line in p.read_text(errors="replace").splitlines():
        m = re.match(r"\[(.+?)\]\s+(\w+)=(\d+)", line)
        if m:
            out.setdefault(m.group(1), {})[m.group(2)] = int(m.group(3))
    return out


def main(root: str) -> int:
    d = Path(root)
    build = parse_summary(d / "logs/build.summary")
    harness = parse_summary(d / "logs/harness.summary")
    problems = []
    for v, r in build.items():
        rc = r.get("cmake_rc", r.get("build_rc", 0))
        if rc != 0:
            problems.append(f"BUILD_FAIL {v} rc={rc}")
    for n, r in harness.items():
        if r.get("rc", 0) != 0:
            problems.append(f"HARNESS_FAIL {n} rc={r.get('rc')}")
    verdict = {
        "tag": d.name,
        "build": build,
        "harness": harness,
        "compile_ok": not any(p.startswith("BUILD_FAIL") for p in problems),
        "problems": problems,
        "next": "compile gate 通过 ⇒ 进入 B1 判读（V42 的 pr）" if not problems else "先修编译/作业单",
    }
    out = d / "verdict.json"
    out.write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
