#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""static_check.py — CANNJudge 提交面静态体检（零依赖，纯本地）

四类检查（每条都能定生死，且全部不花提交额度）：
  A. UB 预算     按 kernel 里真实的 pipe.InitBuffer(...) 求和，和 EIGH_UB_USABLE 比；
                 同时评估保护条件对平台各 tc 的 n 是否放行 —— 两者不一致就是"静默越界"。
  B. 保护 return 第一个 InitBuffer 之前是否存在超大 n 的早退（RE 会连坐，保护 return 是保命线）。
  C. 内容扫描    平台拒稿高危词 / 禁用设施（PRINTF、getenv）/ 凭据指纹。
  D. 提交面快照  四份源码的 md5 + 行数，可与基线 json 比对（确认"提交的确实是我以为的那份"）。

用法:
  python tools/static_check.py --dir cann-eigh/eigh/best-submit-6of12
  python tools/static_check.py --dir cann-eigh/eigh/versions/20261016-m2-dwfix-largen
  python tools/static_check.py --dir cann-eigh/lstsq/best-submit-1of12 --sym m=512,n=256,k=4,batch=3
  python tools/static_check.py --dir <版> --tc-n 15,16,50,64,200,256 --json out.json
  python tools/static_check.py --dir <版> --save-snapshot snap.json      # 存基线
  python tools/static_check.py --dir <版> --baseline snap.json           # 与基线比

退出码: 0 = 无高危; 1 = 有高危（可直接当提交前的门禁用）。
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

UB_DEFAULT = 188416  # 910B Vector 可用 UB（契约 §5.1 / 代码内 EIGH_UB_USABLE）

# 平台内容扫描实测拒稿词（CHANGELOG 第十二轮："真凶是注释里的高危词，非中文本身"）
HIGH_RISK_WORDS = ["aclnn", "合规", "自研", "绕过", "规避", "题面", "docs/", "漂移", "缓解", "门槛", "破解"]
# 提交版禁用设施（工作规范 5 / 钩子 §12）。实测 PRINTF 探针版本曾被平台接受，
# 故这里按"队规禁用"报 WARN，不判死；凭据与高危词才是 HIGH。
BANNED_TOKENS = ["PRINTF(", "printf(", "getenv(", "std::getenv", "getenv (", "__builtin_printf"]
SECRET_PATTERNS = [
    (r"sk-[A-Za-z0-9]{16,}", "API key 形态"),
    (r"ghp_[A-Za-z0-9]{20,}", "GitHub token 形态"),
    (r"cannjudge_auth", "平台凭据名"),
    (r"Bearer\s+[A-Za-z0-9._\-]{20,}", "Bearer token 形态"),
    (r"(?i)(cookie|password|passwd|token)\s*[:=]\s*['\"][^'\"]{8,}", "疑似明文口令"),
]

INT_TYPES = r"(?:int64_t|int32_t|uint64_t|uint32_t|int16_t|uint16_t|int|unsigned|size_t|long)"


# ---------------------------------------------------------------- C++ 表达式求值
def _find_top(s: str, ch: str) -> int:
    depth = 0
    for i, c in enumerate(s):
        if c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
        elif depth == 0 and c == ch:
            return i
    return -1


def _ternarize(expr: str) -> str:
    i = _find_top(expr, "?")
    if i < 0:
        return expr
    cond, rest = expr[:i], expr[i + 1:]
    depth = nest = 0
    for j, c in enumerate(rest):
        if c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
        elif depth == 0 and c == "?":
            nest += 1
        elif depth == 0 and c == ":":
            if nest == 0:
                return "((%s) if (%s) else (%s))" % (
                    _ternarize(rest[:j]), _ternarize(cond), _ternarize(rest[j + 1:]))
            nest -= 1
    return expr


def cxx_to_py(expr: str) -> str:
    e = " " + expr.strip() + " "
    e = re.sub(r"sizeof\s*\(\s*(?:float|int32_t|uint32_t|int|uint64_t|int64_t)\s*\)", "4", e)
    e = re.sub(r"sizeof\s*\(\s*half\s*\)", "2", e)
    e = re.sub(r"sizeof\s*\(\s*(?:uint8_t|int8_t)\s*\)", "1", e)
    e = re.sub(r"sizeof\s*\(\s*\w+\s*\)", "4", e)          # 兜底：其余按 4 字节
    e = re.sub(r"\(\s*%s\s*\)" % INT_TYPES, "", e)          # 去 C 风格强转
    e = re.sub(r"\b(0x[0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"(?<![=!<>])!(?!=)", " not ", e)
    e = re.sub(r"\s/\s", " // ", e)                          # 整型表达式：整数除法
    return _ternarize(e)


def _safe_eval(expr: str, env: dict):
    try:
        # 跨行表达式必须先压成单行：Python 只在括号内允许隐式续行，
        # 顶层的 "+ (x)" 换行会报 IndentationError（needAll 就踩过）。
        code = re.sub(r"\s+", " ", cxx_to_py(expr)).strip()
        return eval(compile(code, "<expr>", "eval"), {"__builtins__": {}}, dict(env))
    except Exception:
        return None


# ---------------------------------------------------------------- 提交面发现
NAME_HINTS = {
    "eigh": ["linalg_eigh.cpp", "linalg_eigh_tiling.h", "tiling_key_linalg_eigh.h"],
    "lstsq": ["linalg_lstsq.cpp", "linalg_lstsq_tiling.h", "tiling_key_linalg_lstsq.h"],
}


def discover(root: Path):
    """返回 [(role, path)]，容忍 op_host/op_kernel 布局与散放的 flat 版本。"""
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix in (".cpp", ".h")]
    picked, used = [], set()
    for p in files:
        n = p.name
        if n in used:
            continue
        role = None
        if re.match(r"^linalg_(eigh|lstsq)_tiling\.h$", n):
            role = "tiling.h"
        elif re.match(r"^tiling_key_linalg_(eigh|lstsq)\.h$", n):
            role = "tiling_key.h"
        elif re.match(r"^linalg_(eigh|lstsq)\.cpp$", n):
            parent = p.parent.name.lower()
            if "host" in parent or "host" in n:
                role = "host.cpp"
            elif "kernel" in parent:
                role = "kernel.cpp"
            else:
                role = None  # 散放：后面按长度区分
        elif re.match(r"^op_host_linalg_(eigh|lstsq)\.cpp$", n):
            role = "host.cpp"
        elif re.match(r"^linalg_(eigh|lstsq)_(?:host|kernel)_?.*\.cpp$", n):
            role = "host.cpp" if "host" in n else "kernel.cpp"
        if role and role not in used:
            used.add(role)
            picked.append((role, p))
    # 散放目录里同名的 kernel/host 无法从路径区分：按行数（kernel 通常明显更长）
    cpps = [x for x in picked if x[0] == "kernel.cpp"]
    if not cpps:
        cand = [p for p in files if re.match(r"^linalg_(eigh|lstsq)\.cpp$", p.name)]
        cand.sort(key=lambda p: p.stat().st_size, reverse=True)
        if cand:
            picked.append(("kernel.cpp", cand[0]))
            if len(cand) > 1:
                picked.append(("host.cpp", cand[1]))
    return picked


def md5(p: Path) -> str:
    h = hashlib.md5()
    h.update(p.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------- A. UB 预算
def eval_ub(kernel_text: str, syms: dict, ns):
    """返回 (buffers, limit, unresolved)。buffers=[(name, expr, {n: bytes})]"""
    m = re.search(r"(?:EIGH_)?UB_USABLE\s*[=:]\s*\(?\s*(\d+)", kernel_text)
    limit = int(m.group(1)) if m else UB_DEFAULT

    env = {"alignUp8": lambda x: (int(x) + 7) & ~7, "n": 0,
           "EIGH_UB_USABLE": limit, "UB_USABLE": limit, "EIGH_UB_SAFE": limit}
    env.update(syms)

    # 1) const T name = expr;（含跨行三目）
    decls = {}
    for mm in re.finditer(r"(?:const\s+)?%s\s+(\w+)\s*=\s*([^;{}]+);" % INT_TYPES, kernel_text):
        decls.setdefault(mm.group(1), mm.group(2).strip())
    # 2) 成员赋值 mN = n;  （lstsq 的 Init 走这条）
    for mm in re.finditer(r"\b(m[A-Z]\w*)\s*=\s*([^;{}]+);", kernel_text):
        decls.setdefault(mm.group(1), mm.group(2).strip())

    # 变量解析必须**按每个 n 分别做**：aUbFloats/m1Floats 这类量依赖 n，
    # 用固定 n 解析会把"分段公式"塌成单一取值（曾把 n=50 的 m1Floats 算成 16）。
    def resolve_for(n):
        e0 = {**env, "n": n}
        res = {}
        for _ in range(8):
            progress = False
            for k, expr in decls.items():
                if k in res:
                    continue
                v = _safe_eval(expr, {**e0, **res})
                if isinstance(v, (int, float)):
                    res[k] = int(v)
                    progress = True
            if not progress:
                break
        return {**e0, **res}, res, {k for k in decls if k not in res}

    bufs = []
    per_n_env, unresolved = {}, set()
    for n in ns:
        per_n_env[n], _, unres = resolve_for(n)
        unresolved |= unres

    for mm in re.finditer(r"\.InitBuffer\s*\(\s*(\w+)\s*,\s*(.+?)\)\s*;", kernel_text, re.S):
        name, expr = mm.group(1), mm.group(2).strip()
        per_n = {}
        for n in ns:
            v = _safe_eval(expr, per_n_env[n])
            per_n[n] = int(v) if isinstance(v, (int, float)) else None
        bufs.append((name, re.sub(r"\s+", " ", expr), per_n))
    return bufs, limit, sorted(unresolved), per_n_env


# ---------------------------------------------------------------- B. 保护 return
def find_guards(kernel_text: str):
    """InitBuffer 之前、body 仅为 return 的**尺寸守卫**（支持带/不带花括号）。

    只保留同时提到 n 与 UB 常量的条件：`k == 0` 这类循环守卫、
    `GetSubBlockNum()` 这类仿真环境守卫都与"UB 放不放得下"无关，收进来会误判。
    """
    first_init = kernel_text.find(".InitBuffer")
    head = kernel_text if first_init < 0 else kernel_text[:first_init]
    head = re.sub(r"/\*.*?\*/", "", head, flags=re.S)            # 去块注释
    head = re.sub(r"//[^\n]*", "", head)                          # 去行注释
    out = []
    for mm in re.finditer(r"if\s*\(([^;{}]{1,240})\)\s*\{?\s*return\s*;", head):
        cond = re.sub(r"\s+", " ", mm.group(1)).strip()
        has_limit = re.search(r"UB_USABLE|MAX_N|UB_SAFE", cond)
        # 尺寸符号：eigh 用 n；lstsq 用 mN/mK/mMp 或 need* 派生量
        has_size = re.search(r"\b(n|mN|mK|mMp|mBatch|need[A-Za-z]*|rowAlloc|tAlloc)\b", cond)
        if has_limit and has_size:
            out.append(cond)
    return out


def guard_admits(guard: str, n: int, syms: dict, resolved):
    v = _safe_eval(guard, {**syms, **resolved, "n": n})
    return None if v is None else (not bool(v))


# ---------------------------------------------------------------- C. 内容扫描
def scan_text(path: Path):
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    hits = []
    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        in_comment = stripped.startswith("//") or stripped.startswith("*") or stripped.startswith("/*")
        for w in HIGH_RISK_WORDS:
            if w in line:
                hits.append(("HIGH", w, i, in_comment, stripped[:120]))
        for t in BANNED_TOKENS:
            if t in line:
                hits.append(("WARN", t, i, in_comment, stripped[:120]))
        for pat, why in SECRET_PATTERNS:
            if re.search(pat, line):
                hits.append(("SECRET", why, i, in_comment, stripped[:120]))
    return hits


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="版本目录（含 op_kernel/op_host，或 flat 四文件）")
    ap.add_argument("--sym", default="", help="额外符号，如 m=512,n=256,k=4,batch=3")
    ap.add_argument("--tc-n", default="", help="要评估的 n 列表（逗号分隔）；默认 eigh 的 6 档")
    ap.add_argument("--json", default="", help="把结果写成 json")
    ap.add_argument("--save-snapshot", default="", help="把四文件 md5 存为基线")
    ap.add_argument("--baseline", default="", help="与基线 json 比对")
    ap.add_argument("--quiet-pass", action="store_true", help="只打印结论行")
    a = ap.parse_args()

    root = Path(a.dir).expanduser().resolve()
    if not root.exists():
        print("!! 目录不存在: %s" % root)
        return 2

    syms = {}
    for kv in filter(None, (s.strip() for s in a.sym.split(","))):
        k, _, v = kv.partition("=")
        try:
            syms[k.strip()] = int(v)
        except ValueError:
            print("!! --sym 只接受整数: %s" % kv)
            return 2

    files = discover(root)
    print("=" * 78)
    print("静态体检  %s" % root)
    print("=" * 78)
    if not files:
        print("!! 没找到提交面源码")
        return 2

    fatal = 0
    result = {"dir": str(root), "files": {}, "checks": {}}

    issues, warns = [], []

    def block(msg):
        nonlocal fatal
        fatal += 1
        issues.append(msg)

    # ---- D. 快照
    print("\n[D] 提交面四文件")
    snap = {}
    for role, p in sorted(files):
        t = p.read_text(encoding="utf-8", errors="replace")
        snap[role] = {"path": str(p.relative_to(root)), "md5": md5(p),
                      "lines": t.count("\n") + 1, "bytes": p.stat().st_size}
        print("    %-14s %-34s %7d 行  %9d B  md5 %s"
              % (role, snap[role]["path"], snap[role]["lines"], snap[role]["bytes"], snap[role]["md5"]))
    result["files"] = snap
    if len(snap) < 4:
        print("    ⚠ 只识别到 %d/4 个文件（缺 tiling.h / tiling_key.h 时提交必编译失败）" % len(snap))
        block("提交面只识别到 %d/4 个文件" % len(snap))

    if a.baseline and Path(a.baseline).exists():
        base = json.loads(Path(a.baseline).read_text(encoding="utf-8"))
        print("\n[D2] 与基线比对 (%s)" % a.baseline)
        for role in sorted(set(base) | set(snap)):
            b, c = base.get(role, {}).get("md5"), snap.get(role, {}).get("md5")
            if b == c:
                print("    %-14s 未变" % role)
            elif b is None:
                print("    %-14s 新增" % role)
            elif c is None:
                print("    %-14s 缺失" % role)
            else:
                dl = snap[role]["lines"] - base[role]["lines"]
                print("    %-14s 变了 (%+d 行)" % (role, dl))
    if a.save_snapshot:
        Path(a.save_snapshot).parent.mkdir(parents=True, exist_ok=True)
        Path(a.save_snapshot).write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n    基线已存 -> %s" % a.save_snapshot)

    # ---- A. UB 预算
    kern = next((p for role, p in files if role == "kernel.cpp"), None)
    ktext = kern.read_text(encoding="utf-8", errors="replace") if kern else ""
    tc_n = [int(x) for x in a.tc_n.split(",") if x.strip()] if a.tc_n else (
        [syms["n"]] if "n" in syms else [15, 16, 50, 64, 200, 256])
    print("\n[A] UB 预算（n = %s）" % ",".join(map(str, tc_n)))
    bufs, limit, unresolved, ubenv = eval_ub(ktext, syms, tc_n)
    if not bufs:
        print("    ⚠ 未发现 .InitBuffer(...)，本项跳过")
    else:
        if unresolved:
            used = set()
            for _, expr, _ in bufs:
                used |= set(re.findall(r"\b[A-Za-z_]\w*\b", expr))
            rel = sorted((used & set(unresolved)) - set(syms) - {"n", "alignUp8"})
            if rel:
                print("    ⚠ 未能求值的符号: %s（UB 合计=下界，不是判据）" % ", ".join(rel[:12]))
        tot = {n: 0 for n in tc_n}
        unknown_n = set()
        for name, expr, per_n in bufs:
            row = []
            for n in tc_n:
                v = per_n[n]
                if v is None:
                    unknown_n.add(n)
                    row.append("   ?  ")
                else:
                    tot[n] += v
                    row.append("%6d" % v)
            print("    %-8s %-52s %s" % (name, expr[:52], " ".join(row)))
        print("    %-8s %-52s %s" % ("合计B", "", " ".join(
            ("%6d" % tot[n]) if n not in unknown_n else "   ?  " for n in tc_n)))
        print("    %-8s %-52s %s" % ("上限", "EIGH_UB_USABLE", " ".join("%6d" % limit for _ in tc_n)))
        print("    %-8s %-52s %s" % ("余量B", "limit - 合计", " ".join(
            ("%6d" % (limit - tot[n])) if n not in unknown_n else "   ?  " for n in tc_n)))

        # ---- B. 保护 return 与预算是否一致
        guards = find_guards(ktext)
        print("\n[B] 保护 return（InitBuffer 之前）: %d 条" % len(guards))
        for g in guards:
            print("    if (%s) return;" % (g[:110] + ("..." if len(g) > 110 else "")))
        if not guards:
            print("    ⚠ 没找到带 return 的早退守卫 —— 超大 n 会直接 InitBuffer 越界（RE 连坐）")
            block("缺少 UB 尺寸守卫（超大 n 会静默越界 / RE 连坐）")

        print("\n[B2] 平台 tc 准入 × UB 余量")
        print("    %6s %-10s %10s %10s  %s" % ("n", "准入", "UB合计B", "余量B", "判读"))
        verdict = {}
        for n in tc_n:
            admitted = True
            known = True
            if guards:
                vs = [guard_admits(g, n, syms, ubenv.get(n, {})) for g in guards]
                if any(v is None for v in vs):
                    known = False
                else:
                    admitted = all(vs)
            total = tot[n] if n not in unknown_n else None
            if not known:
                msg = "守卫含不可求值符号，人工确认"
            elif not admitted:
                msg = "★ 该 tc 直接 return（分数恒 0）"
            elif total is None:
                msg = "UB 无法求值"
            elif total > limit:
                msg = "★ 越界：守卫放行但 UB 超 %.0f%%" % (100.0 * (total - limit) / limit)
                block("n=%d 守卫放行但 UB 超 %.0f%%（%d > %d B）"
                      % (n, 100.0 * (total - limit) / limit, total, limit))
            else:
                msg = "OK（余 %d B / %.0f%%）" % (limit - total, 100.0 * (limit - total) / limit)
            verdict[n] = {"admitted": admitted if known else None, "ub_bytes": total, "msg": msg}
            print("    %6d %-10s %10s %10s  %s"
                  % (n, "放行" if admitted else "return", total if total is not None else "?",
                     (limit - total) if total is not None else "?", msg))
        result["checks"]["ub"] = {"limit": limit, "buffers": [
            {"name": b[0], "expr": b[1], "bytes": b[2]} for b in bufs], "guard": verdict}

    # ---- C. 内容扫描
    print("\n[C] 平台内容扫描")
    all_hits = []
    for role, p in sorted(files):
        for h in scan_text(p):
            all_hits.append((role,) + h)
    if not all_hits:
        print("    ✅ 高危词 / 禁用设施 / 凭据 均未命中")
    else:
        for role, sev, what, line, in_comment, text in all_hits:
            tag = {"HIGH": "高危词", "WARN": "队规禁用", "SECRET": "凭据"}[sev]
            loc = "注释" if in_comment else "代码"
            print("    [%-6s] %-8s %-4s %-12s L%-5d %s" % (sev, tag, loc, role, line, text))
            if sev in ("HIGH", "SECRET"):
                block("%s命中：%s（%s L%d，%s）" % (tag, what, role, line, loc))
            else:
                warns.append("%s（%s L%d）" % (what, role, line))
        print("    提示：高危词即使在注释里也会被拒稿（CHANGELOG 第十二轮实测）；"
              "PRINTF/getenv 属队规禁用项，提交前应按规范 5 清空")
    result["checks"]["scan"] = [
        {"file": r, "severity": s, "kind": k, "line": ln, "in_comment": c, "text": t}
        for r, s, k, ln, c, t in all_hits]

    print("\n" + "=" * 78)
    if fatal:
        print("结论：❌ 阻断 %d 项 / 提示 %d 项 —— 提交前必须处理" % (fatal, len(warns)))
    else:
        print("结论：✅ 静态检查通过（提示 %d 项）" % len(warns))
    for i, m in enumerate(issues, 1):
        print("  阻断%d. %s" % (i, m))
    if warns:
        kinds = {}
        for w in warns:
            key, _, loc = w.partition("（")
            kinds.setdefault(key, []).append(loc.rstrip("）"))
        for k, locs in kinds.items():
            shown = ", ".join(locs[:3]) + (" …" if len(locs) > 3 else "")
            print("  提示. %s × %d  [%s]" % (k, len(locs), shown))
    print("=" * 78)

    if a.json:
        result["fatal"] = fatal
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print("json -> %s" % a.json)
    return 1 if fatal else 0


if __name__ == "__main__":
    sys.exit(main())
