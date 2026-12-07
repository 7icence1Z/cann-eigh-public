#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""analyze_result.py — 把远端下回来的 result.tar.gz 变成一句人话：「编过了没 / 错在哪一行」

为什么要有它
  远端只在浏览器里，回传回来的是一坨日志。手翻 build.log 找第一条 error 很费眼，
  而且「build_rc=0 但没产出 custom_opp_*.run」这种伪成功最容易漏。

用法
  python tools/analyze_result.py result.tar.gz            # 直接吃压缩包
  python tools/analyze_result.py <解压后的目录>            # 也能吃目录（含 logs/）
  python tools/analyze_result.py result.tar.gz --json out.json
  python tools/analyze_result.py result.tar.gz --errors 8 # 每个失败变体多列几条

输出四段
  1. 环境：架构 / CANN 路径 / cmake / npu-smi 有没有
  2. 逐变体裁决：cmake_rc / build_rc / 有没有产物 / 源文件在哪
  3. 失败详情：第一条 error + 前后文（没有 error 行就贴日志尾巴 —— 常见于子进程失败）
  4. 下一步：直接告诉你现在该改什么、该不该重传
"""
import argparse
import json
import re
import sys
import tarfile
import tempfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RE_ENV = re.compile(r"^(ASCEND_HOME_PATH|cmake version|npu-smi)")
RE_CMAKE = re.compile(r"^\[(?P<v>[^\]]+)\]\s+cmake_rc=(?P<rc>-?\d+)")
RE_BUILD = re.compile(r"^\[(?P<v>[^\]]+)\]\s+build_rc=(?P<rc>-?\d+)")
RE_NOPKG = re.compile(r"^\[(?P<v>[^\]]+)\]\s+no custom_opp")
RE_HARNESS = re.compile(r"^\[harness:(?P<n>[^\]]+)\]\s+rc=(?P<rc>-?\d+)")
RE_ERR = re.compile(r"(error:|fatal error|Error \d+:|undefined reference)")


def unpack(src: Path, tmp: Path) -> Path:
    """tar.gz → 解到临时目录；已经是目录就直接用。"""
    if src.is_dir():
        return src
    with tarfile.open(src, "r:*") as tf:
        tf.extractall(tmp)
    for cand in (tmp, tmp / "result", tmp / "pkg"):
        if (cand / "logs").is_dir():
            return cand
    return tmp


def read(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def parse_summary(text: str):
    """build.summary → {variant: {...}} + harness 结果。"""
    vs, hs = {}, []
    cur = None
    for raw in text.splitlines():
        line = raw.rstrip()
        m = RE_CMAKE.match(line)
        if m:
            cur = m.group("v")
            vs.setdefault(cur, {"cmake_rc": None, "build_rc": None, "pkg": [], "no_pkg": False, "errs": []})
            vs[cur]["cmake_rc"] = int(m.group("rc"))
            continue
        m = RE_BUILD.match(line)
        if m:
            cur = m.group("v")
            vs.setdefault(cur, {"cmake_rc": None, "build_rc": None, "pkg": [], "no_pkg": False, "errs": []})
            vs[cur]["build_rc"] = int(m.group("rc"))
            continue
        m = RE_NOPKG.match(line)
        if m:
            vs.setdefault(m.group("v"), {"cmake_rc": None, "build_rc": None, "pkg": [], "no_pkg": False, "errs": []})
            vs[m.group("v")]["no_pkg"] = True
            continue
        m = RE_HARNESS.match(line)
        if m:
            hs.append((m.group("n"), int(m.group("rc"))))
            continue
        if line.startswith("[") and "]" in line:
            # [variant] start ... / 其它带变体前缀的行：切换上下文
            cur = line[1:line.index("]")]
            continue
        # 产物行 / 错误行都归到当前变体
        if cur and re.search(r"custom_opp_\S+\.run", line):
            vs[cur].setdefault("pkg", []).append(line.strip())
        elif cur and RE_ERR.search(line):
            vs[cur]["errs"].append(line.strip())
    return vs, hs


def first_errors(log: Path, limit: int):
    """从 build.log 抓 error，带前一行上下文。"""
    txt = read(log).splitlines()
    out = []
    for i, line in enumerate(txt):
        if RE_ERR.search(line):
            ctx = txt[max(0, i - 1):i + 2]
            out.append("\n".join("    " + c for c in ctx))
            if len(out) >= limit:
                break
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="result.tar.gz 或含 logs/ 的目录")
    ap.add_argument("--errors", type=int, default=3, help="每个变体列几条 error（默认 3）")
    ap.add_argument("--tail", type=int, default=15, help="没有 error 行时贴多少行日志尾巴")
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    src = Path(a.path).expanduser()
    if not src.exists():
        print("!! 找不到 %s" % src)
        return 2

    tmp = Path(tempfile.mkdtemp(prefix="result-"))
    root = unpack(src, tmp)
    logs = root / "logs"
    if not logs.is_dir():
        print("!! 这个包里没有 logs/ 目录，确认下载的是 result.tar.gz")
        return 2

    summary = read(logs / "build.summary")
    envtxt = read(logs / "env.log")
    vs, hs = parse_summary(summary)

    # 没有 summary 但日志在：退回按文件名推断变体
    if not vs:
        for lg in sorted(logs.glob("*.build.log")):
            v = lg.name[:-len(".build.log")]
            vs[v] = {"cmake_rc": None, "build_rc": None, "pkg": [], "no_pkg": False, "errs": []}

    print("=" * 78)
    print("result 分析  <-  %s" % src.name)
    print("=" * 78)

    # ---------- 1) 环境 ----------
    print("\n[1] 环境")
    if envtxt:
        for line in envtxt.splitlines():
            if RE_ENV.search(line) or "not found" in line or "image-version" in line or re.match(r"^(aarch64|x86_64)", line):
                print("    " + line.strip()[:110])
        if "npu-smi: not found" in envtxt:
            print("    ⚠ npu-smi 不在 PATH（W15 也这样）—— 不影响编译，只影响看卡")
    else:
        print("    ⚠ 没有 env.log")

    # ---------- 2) 逐变体裁决 ----------
    print("\n[2] 逐变体裁决")
    green, red = [], []
    for v, d in vs.items():
        ok = (d["cmake_rc"] == 0) and (d["build_rc"] == 0) and not d["no_pkg"]
        (green if ok else red).append(v)
        pkg = "; ".join(p.split()[-1] for p in d["pkg"]) if d["pkg"] else "—"
        print("    %s %-16s cmake=%-4s build=%-4s 产物=%s"
              % ("✅" if ok else "❌", v, d["cmake_rc"], d["build_rc"], pkg))
    if not vs:
        print("    ⚠ 没有任何变体记录（build.summary 为空？）")

    # ---------- 3) 失败详情 ----------
    if red:
        print("\n[3] 失败详情")
        for v in red:
            d = vs[v]
            log = logs / ("%s.build.log" % v)
            print("\n  ── %s ──" % v)
            if d["cmake_rc"] not in (0, None):
                print("    cmake 阶段就失败了，先看 logs/%s.cmake.log：" % v)
                for line in read(logs / ("%s.cmake.log" % v)).splitlines()[-a.tail:]:
                    print("      " + line[:120])
                continue
            errs = first_errors(log, a.errors) if log.exists() else []
            if not errs and d["errs"]:
                errs = ["    " + e for e in d["errs"][:a.errors]]
            if errs:
                for e in errs:
                    print(e)
            elif log.exists():
                print("    （日志里没有 error 行，贴尾部 %d 行）" % a.tail)
                for line in read(log).splitlines()[-a.tail:]:
                    print("      " + line[:120])
            else:
                print("    ⚠ 连 build.log 都没有：编译可能根本没启动（看 cmake_rc）")
            if d["no_pkg"] and d["build_rc"] == 0:
                print("    ⚠ 伪成功：rc=0 但没产出 custom_opp_*.run —— 查 op_kernel 是否真的被引用")
    else:
        print("\n[3] 失败详情\n    无（全部通过）")

    # ---------- 4) harness ----------
    print("\n[4] harness")
    if hs:
        for n, rc in hs:
            print("    %s %s rc=%d" % ("✅" if rc == 0 else "❌", n, rc))
    else:
        print("    无（本次包没带 harness，或 harness 一个都没跑）")

    # ---------- 5) 下一步 ----------
    print("\n[5] 下一步")
    if not vs:
        print("    包是空的或格式不对 —— 确认远端跑的是 bash remote_run.sh 而不是别的脚本")
    elif red:
        print("    ① 按上面第一条 error 改本地源码（别一次改两处，规范 4）")
        print("    ② 改完重新打包（只打失败的那个变体，省流量）：")
        print("       python tools/pack_upload.py --tag <新tag> --variant %s=<目录>" % red[0])
        print("    ③ 重传后只跑那一个变体；eigh/lstsq 里已过的那个不用再验")
    else:
        print("    ✅ 真编译全过 —— 这是本地补不上的那一层，已经拿到。")
        print("    下一棒选一个：")
        print("      A) 提交平台（拿 pr/time，走 submit3_direct.js + pull-results.sh）")
        print("      B) 真机跑数值：先看 harness/10-msopst-introspect.log 里的 -h 输出，")
        print("         再按真实接口写数值 harness（不要猜 -i 的 json 结构）")
    print("=" * 78)

    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(
            {"variants": vs, "harness": hs, "green": green, "red": red,
             "verdict": "green" if vs and not red else ("red" if red else "empty")},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print("json -> %s" % a.json)
    return 0 if vs and not red else 1


if __name__ == "__main__":
    sys.exit(main())
