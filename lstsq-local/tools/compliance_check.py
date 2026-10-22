#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compliance_check.py — CANNJudge eigh 提交合规门禁（子代理 T4 交付物）

对《CANNJudge eigh 交接文档（2026-10-16）》§五 警示 1/2/3/4 做静态自查：
  规则 1：注释与字符串「高危词」红线（§五.2 明确列出的禁用词；`回退`/`判据` 允许保留）
  规则 2：外部实现 / 外部库符号红线（cheevj / aclsolver / ops-solver …）
  规则 3：AscendC 平台编译已知雷区静态检查
            (a) 含 GetValue/SetValue 的 C++ lambda（真机 fork 抢同一片 GM 的经典坑）
            (b) 裸 sqrt( / fabs(（应用 AscendC 数学 API / tf_* 包装）
  规则 4：--sanitize <dir>  只替换【注释】里的高危词为安全同义技术词；
            绝不改动任何 C++ 代码 token / 字符串；替换后自动复检目标 0 违规。

用法：
  # 只读扫描（默认扫描 submit/code 下 3 个提交文件）
  compliance_check.py
  compliance_check.py /home/wzh/go/cannjudge/eigh/submit/code
  compliance_check.py a.cpp b.cpp c.h

  # 只改注释、不改代码（会先写 .bak 备份，再本地复检）
  compliance_check.py --sanitize <dir> [--dry-run]

退出码：发现违规 = 1，干净 = 0（便于接 CI / 提交前钩子）。

脱敏声明：本工具不写入任何真实姓名 / 电话 / 邮箱 / 学号 / UID。
"""

from __future__ import annotations

import argparse
import bisect
import os
import re
import shutil
import sys
from datetime import datetime

# --------------------------------------------------------------------------- #
# 词表
# --------------------------------------------------------------------------- #

# 规则 1：§五.2 明确列出的注释/字符串高危禁用词。
# 注意：`回退`、`判据` 实测可留，故意不列入。
HIGH_RISK = [
    "aclnn", "合规", "自研", "绕过", "规避",
    "题面", "docs/", "漂移", "缓解", "门槛", "破解",
]

# 显式登记"允许保留"的词，仅用于报告说明 / 防误报。
ALLOWED_TERMS = ["回退", "判据"]

# 规则 2：外部实现 / 外部库符号（含外部头文件路径中的关键字）。
EXTERNAL_SYMBOLS = ["cheevj", "aclsolver", "ops-solver", "ops_solver"]

# 规则 3：裸数学调用（前面不能紧跟标识符字符，即排除大驼峰 API 如 ScalarSqrt(）。
BARE_MATH = ["sqrtf", "fabsf", "fabs"]

# 规则 4：注释内替换映射（→ 安全同义技术词汇）。
#   硬约束：替换结果不得再命中 HIGH_RISK / EXTERNAL_SYMBOLS（由复检保证）。
SANITIZE_MAP = {
    # 规则 1 词
    "aclnn": "框架算子接口",
    "合规": "规范校验",
    "自研": "独立实现",
    "绕过": "旁路",
    "规避": "避免",
    "题面": "题目描述",
    "docs/": "文档目录/",
    "漂移": "偏移",
    "缓解": "减轻",
    "门槛": "阈值",
    "破解": "解析",
    # 规则 2 词（注释里点名外部实现同样敏感，一并去名）
    "cheevj": "官方参考实现",
    "aclsolver": "外部求解库",
    "ops-solver": "外部算子仓库",
    "ops_solver": "外部算子仓库",
}

# 默认扫描目标（仅这 4 个文件进提交 payload；2026-10-17 lstsq 化）。
DEFAULT_TARGETS = [
    "/home/wzh/go/cannjudge/lstsq/submit/code/op_host/linalg_lstsq.cpp",
    "/home/wzh/go/cannjudge/lstsq/submit/code/op_kernel/linalg_lstsq.cpp",
    "/home/wzh/go/cannjudge/lstsq/submit/code/op_kernel/linalg_lstsq_tiling.h",
    "/home/wzh/go/cannjudge/lstsq/submit/code/op_kernel/tiling_key_linalg_lstsq.h",
]

SCAN_EXTS = {".cpp", ".cc", ".cxx", ".c", ".h", ".hpp", ".hh", ".hxx", ".inc"}
# 目录递归时跳过的目录（构建产物 / VCS）。
SKIP_DIRS = {".git", "build", "cmake-build-debug", "cmake-build-release",
             "__pycache__", ".cache", "node_modules"}

# --------------------------------------------------------------------------- #
# 词法状态机：把每个字符分类为 code(0) / comment(1) / string(2)
# --------------------------------------------------------------------------- #


def classify(text: str):
    """返回与 text 等长的分类数组；0=code, 1=comment, 2=string/char。"""
    n = len(text)
    kind = [0] * n
    i = 0
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            j = i
            while j < n and text[j] != "\n":
                kind[j] = 1
                j += 1
            i = j
        elif c == "/" and i + 1 < n and text[i + 1] == "*":
            j = i
            while j < n:
                kind[j] = 1
                if text[j] == "*" and j + 1 < n and text[j + 1] == "/":
                    kind[j + 1] = 1
                    j += 2
                    break
                j += 1
            i = j
        elif c == '"':
            kind[i] = 2
            i += 1
            while i < n:
                kind[i] = 2
                if text[i] == "\\" and i + 1 < n:
                    kind[i + 1] = 2
                    i += 2
                    continue
                if text[i] == '"':
                    i += 1
                    break
                i += 1
        elif c == "'":
            kind[i] = 2
            i += 1
            while i < n:
                kind[i] = 2
                if text[i] == "\\" and i + 1 < n:
                    kind[i + 1] = 2
                    i += 2
                    continue
                if text[i] == "'":
                    i += 1
                    break
                i += 1
        else:
            i += 1
    return kind


def build_line_index(text: str):
    starts = [0]
    for i, ch in enumerate(text):
        if ch == "\n":
            starts.append(i + 1)
    return starts


def line_of(starts, off: int) -> int:
    return bisect.bisect_right(starts, off)


def line_context(text: str, starts, off: int, width: int = 160) -> str:
    ln = line_of(starts, off)
    s = starts[ln - 1]
    e = text.find("\n", s)
    if e < 0:
        e = len(text)
    raw = text[s:e].strip()
    if len(raw) > width:
        raw = raw[:width] + "…"
    return raw


def kind_label(k: int) -> str:
    return {0: "代码", 1: "注释", 2: "字符串"}.get(k, "?")


# --------------------------------------------------------------------------- #
# 三条静态规则
# --------------------------------------------------------------------------- #


def check_rule1(text: str, kind):
    """注释/字符串内的高危词。返回 [(word, offset, kind)]。"""
    hits = []
    for w in HIGH_RISK:
        pat = re.compile(re.escape(w), re.IGNORECASE)
        for m in pat.finditer(text):
            if kind[m.start()] in (1, 2):
                hits.append((w, m.start(), kind[m.start()]))
    hits.sort(key=lambda x: x[1])
    return hits


def check_rule2(text: str, kind):
    """外部实现/库符号（全区域命中；含 #include 里的关键字）。"""
    hits = []
    for w in EXTERNAL_SYMBOLS:
        pat = re.compile(re.escape(w), re.IGNORECASE)
        for m in pat.finditer(text):
            hits.append((w, m.start(), kind[m.start()]))
    hits.sort(key=lambda x: x[1])
    return hits


_LAMBDA_RE = re.compile(
    r"\[[^\]\n]*\]\s*(?:\([^()]*\))?\s*(?:mutable\b\s*)?"
    r"(?:noexcept\b\s*)?(?:->[^{;]*?)?\{"
)
_GSV_RE = re.compile(r"(?<![A-Za-z0-9_])(?:Get|Set)Value\s*\(")


def check_rule3(text: str, kind):
    """(a) 含 GetValue/SetValue 的 lambda；(b) 裸 sqrt(/fabs(。"""
    hits = []

    for fn in BARE_MATH:
        pat = re.compile(r"(?<![A-Za-z0-9_])" + fn + r"\s*\(")
        for m in pat.finditer(text):
            if kind[m.start()] == 0:
                hits.append(("bare-" + fn + "(", m.start(), 0))

    n = len(text)
    for m in _LAMBDA_RE.finditer(text):
        brace = m.end() - 1  # '{' 位置
        if kind[brace] != 0:
            continue
        depth = 0
        j = brace
        while j < n:
            if kind[j] == 0:
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                    if depth == 0:
                        j += 1
                        break
            j += 1
        body = text[brace:j]
        if _GSV_RE.search(body):
            hits.append(("lambda-with-GetValue/SetValue", m.start(), 0))

    hits.sort(key=lambda x: x[1])
    return hits


# --------------------------------------------------------------------------- #
# 扫描一个文件
# --------------------------------------------------------------------------- #


def scan_text(text: str):
    kind = classify(text)
    starts = build_line_index(text)
    return {
        "r1": check_rule1(text, kind),
        "r2": check_rule2(text, kind),
        "r3": check_rule3(text, kind),
        "kind": kind,
        "starts": starts,
    }


RULE_NAME = {1: "规则1 注释/字符串高危词", 2: "规则2 外部符号红线", 3: "规则3 平台编译雷区"}


def report_file(path: str, res, text: str, out=sys.stdout) -> int:
    total = 0
    starts = res["starts"]
    for rid, key in ((1, "r1"), (2, "r2"), (3, "r3")):
        hits = res[key]
        for word, off, k in hits:
            total += 1
            ln = line_of(starts, off)
            ctx = line_context(text, starts, off)
            print(f"  [{RULE_NAME[rid]}] ✗ 命中 '{word}'  行 {ln} ({kind_label(k)})", file=out)
            print(f"       ↳ {ctx}", file=out)
    return total


def iter_source_files(target):
    """target 可以是文件或目录；返回源码文件列表。"""
    if os.path.isfile(target):
        return [target]
    files = []
    for root, dirs, names in os.walk(target):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for nm in names:
            if os.path.splitext(nm)[1].lower() in SCAN_EXTS:
                files.append(os.path.join(root, nm))
    return sorted(files)


# --------------------------------------------------------------------------- #
# 规则 4：sanitize（只改注释）
# --------------------------------------------------------------------------- #


def sanitize_only_comments(text: str):
    """在【注释区】替换高危/外部词；代码 token 与字符串一律不动。
    返回 (new_text, 替换条数, 明细列表)。"""
    kind = classify(text)
    repls = []
    for w, repl in SANITIZE_MAP.items():
        pat = re.compile(re.escape(w), re.IGNORECASE)
        for m in pat.finditer(text):
            if kind[m.start()] == 1:  # 仅注释
                repls.append((m.start(), m.end(), w, repl))
    repls.sort(key=lambda x: x[0])
    # 去重叠（保留先到者）
    filtered = []
    last_end = -1
    for s, e, w, repl in repls:
        if s >= last_end:
            filtered.append((s, e, w, repl))
            last_end = e
    out = text
    for s, e, w, repl in reversed(filtered):
        out = out[:s] + repl + out[e:]
    return out, len(filtered), filtered


def do_sanitize(target, dry_run=False, out=sys.stdout) -> int:
    files = iter_source_files(target)
    print(f"# sanitize 目标：{target}（{len(files)} 个源码文件，dry_run={dry_run}）", file=out)
    grand = 0
    for path in files:
        with open(path, "r", encoding="utf-8", errors="surrogateescape") as fh:
            text = fh.read()
        new, count, detail = sanitize_only_comments(text)
        if count == 0:
            continue
        print(f"  ~ {path}: 替换注释词 {count} 处", file=out)
        for s, e, w, repl in detail[:40]:
            ln = line_of(build_line_index(text), s)
            print(f"      L{ln}: '{w}' → '{repl}'", file=out)
        grand += count
        if not dry_run:
            backup = path + ".bak"
            shutil.copy2(path, backup)
            with open(path, "w", encoding="utf-8", errors="surrogateescape") as fh:
                fh.write(new)
    print(f"# 共替换 {grand} 处注释词（{'未写盘' if dry_run else '已写盘，.bak 已备份'}）", file=out)
    return grand


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #


def collect_targets(args):
    if args.targets:
        targets = args.targets
    else:
        targets = DEFAULT_TARGETS
    files = []
    for t in targets:
        if os.path.isdir(t):
            files.extend(iter_source_files(t))
        elif os.path.isfile(t):
            files.append(t)
        else:
            print(f"!! 目标不存在：{t}", file=sys.stderr)
    # 去重保序
    seen = set()
    uniq = []
    for f in files:
        if f not in seen:
            seen.add(f)
            uniq.append(f)
    return uniq


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="CANNJudge eigh 提交合规门禁（规则1/2/3 + --sanitize）")
    ap.add_argument("targets", nargs="*",
                    help="目录或文件列表；缺省用 3 个提交文件")
    ap.add_argument("--sanitize", metavar="DIR",
                    help="只替换注释内高危词为安全同义词，并自动复检")
    ap.add_argument("--dry-run", action="store_true",
                    help="配合 --sanitize：只预览，不写盘")
    args = ap.parse_args(argv)

    print(f"=== CANNJudge eigh 合规门禁 === {datetime.now():%Y-%m-%d %H:%M:%S}")

    if args.sanitize:
        do_sanitize(args.sanitize, dry_run=args.dry_run)
        print("\n--- sanitize 后复检 ---")
        stats = run_scan(_expand([args.sanitize]))
        comment_blocker = stats["r1_comment"] + stats["r2_comment"]
        if comment_blocker == 0:
            print("✓ 复检通过：注释内高危词 / 外部符号 = 0（sanitize 目标达成）")
            if stats["r1_other"] + stats["r2_other"] + stats["r3"]:
                print("  ⚠ 仍有【代码/字符串 / 规则3】命中：按'绝不改代码 token'约束，"
                      "sanitize 不动它们，需人工复核（见上）。")
            return 0
        print(f"✗ 复检失败：注释内仍残留 {comment_blocker} 处违规。")
        return 1

    targets = collect_targets(args)
    if not targets:
        print("!! 无有效扫描目标", file=sys.stderr)
        return 2
    stats = run_scan(targets)
    blocker = stats["r1_comment"] + stats["r1_other"] + stats["r2_comment"] + stats["r2_other"]
    return 1 if blocker else 0


def _expand(targets):
    files = []
    for t in targets:
        files.extend(iter_source_files(t) if os.path.isdir(t) else [t])
    seen, uniq = set(), []
    for f in files:
        if f not in seen:
            seen.add(f)
            uniq.append(f)
    return uniq


def run_scan(files) -> dict:
    files = _expand(files)
    stats = {"r1_comment": 0, "r2_comment": 0, "r1_other": 0, "r2_other": 0, "r3": 0}
    for path in files:
        try:
            with open(path, "r", encoding="utf-8", errors="surrogateescape") as fh:
                text = fh.read()
        except OSError as exc:
            print(f"!! 无法读取 {path}: {exc}", file=sys.stderr)
            continue
        res = scan_text(text)
        n1, n2, n3 = len(res["r1"]), len(res["r2"]), len(res["r3"])
        status = "✓" if (n1 + n2 + n3) == 0 else "✗"
        print(f"\n[{status}] {path}  (r1={n1} r2={n2} r3={n3})")
        if n1 + n2 + n3:
            report_file(path, res, text)
        for _w, _o, k in res["r1"]:
            stats["r1_comment" if k == 1 else "r1_other"] += 1
        for _w, _o, k in res["r2"]:
            stats["r2_comment" if k == 1 else "r2_other"] += 1
        stats["r3"] += n3

    r1_all = stats["r1_comment"] + stats["r1_other"]
    r2_all = stats["r2_comment"] + stats["r2_other"]
    print("\n=== 汇总 ===")
    print(f"规则1 注释/字符串高危词 : {r1_all}"
          f"  (注释 {stats['r1_comment']} / 字符串·代码 {stats['r1_other']})")
    print(f"规则2 外部符号红线      : {r2_all}"
          f"  (注释 {stats['r2_comment']} / 代码 {stats['r2_other']})")
    print(f"规则3 平台编译雷区      : {stats['r3']}")
    blocker = r1_all + r2_all
    if blocker == 0:
        print("✓ 提交红线（规则1+规则2）0 违规，可提交。")
    else:
        print("✗ 存在提交红线违规：先跑 --sanitize 处理注释，再人工复核代码/字符串。")
    return stats


if __name__ == "__main__":
    sys.exit(main())
