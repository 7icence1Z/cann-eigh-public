#!/usr/bin/env python3
"""orchestrator.py — 夜间无人值守标准模式三 round 循环（DAG 调度器形态）

架构（用户钦定，2026-10-14 夜）:
  主控 Reasonix（不直接开发，靠上下文压缩存活）
    └─ orchestrator.py（本文件，常驻 DAG 循环，崩溃可续）
         ├─ P0 读现状（平台 pr + CHANGELOG + 上一轮结论）
         ├─ P1 planner  = deepseek-v4.1-flash（go 池 :8791）→ 出「方向 + 验收标准」
         ├─ P2 critics  = [deepseek-v4.1-flash, claude-haiku-5-5, glm-5.3-flash] 隔离评审
         ├─ P3 裁决      = 主控/脚本（采纳/驳回，写 adjudication）
         ├─ P4 执行      = dsh ruflo 会话（gpt-6-luna 经 :7789）按任务书改 kernel
         ├─ P5 验收      = verify.py gate（本地机器验收，信任根）
         ├─ P6 提交      = submit.py（真实提交 + 读平台 pr）
         └─ 落盘 → 下一轮 / 终止

状态外置: rounds/round-<N>.json + state/loop.json + logs/。
终止: 12/12 全通 → 成功终止；连续 K 轮无增益 → 终止；提交次数预算耗尽 → 终止。

用法:
  python orchestrator.py once             # 跑一轮（前台）
  python orchestrator.py daemon           # 常驻（nohup 用）
  python orchestrator.py status           # 看状态
  python orchestrator.py stop             # 置停止标志
"""
import json, os, re, subprocess, sys, time, traceback
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import llm, dsh_client, verify, submit  # noqa

EIGH = "/home/wzh/go/cannjudge/eigh"
STATE = f"{HERE}/state"
ROUNDS = f"{HERE}/rounds"
BRIEFS = f"{HERE}/briefs"
LOGS = f"{HERE}/logs"
LOOP = f"{STATE}/loop.json"
LEDGER = f"{HERE}/ledger.md"
# ★ R12 已平台计分的有效基线（2026-10-15 P0-3，取代旧 BASELINE_PR=6acf010de）：
#   旧基线的 n=25(0.9804)/n=50(0.9801) 是 R12 提分**之前**的值，会让 planner 看到
#   一个不存在的"当前成绩"。真值以下列为准，并在每轮由平台接口回写覆盖。
BASELINE_EFFECTIVE_PR = [1.0, 0.9336, 0, 1.0, 0.9997, 0, 1.0, 0.9453, 0, 1.0, 1.0, 0]
# ★ 硬去重：方向指纹若与 ledger 中"已否证"条目标记重合，纳入禁止集合
FORBID_TAG = "否证"
# ★ 连续零增益多少轮后给 planner 换向提示（早于 STALL_LIMIT，避免一路空转到停）
PIVOT_AT = int(os.environ.get("NIGHTLY_PIVOT_AT", "3"))
# [2026-10-15] 批评者池 4 路（+gpt-6-luna，异源更强）；审核改用 Gemini 4（google 原生协议）
CRITICS = ["deepseek-v4.1-flash", "claude-haiku-5-5", "glm-5.3-flash", "gpt-6-luna"]
REVIEWER = "gemini-4-argon-contributor"
# 双段 planner（用户 2026-10-15 指定）：dsv41 起草 → Gemini 补强/纠偏；失败自动降级为草案
ENHANCE_PLAN = os.environ.get("NIGHTLY_ENHANCE_PLAN", "1") == "1"
PLANNER = "deepseek-v4.1-flash"
# EXECUTOR: gpt-6-luna 经 :7789 responses 大 body（>20KB）socket hang up（2026-10-15 实测，
# 桥/直连/ISP 三层对照排除；小请求 200）。临时切 glm-5.3-flash（:8791 chat passthrough，
# 800KB 级实测稳定 200）。恢复 luna 需上游 responses 大 body 通道修复。
# 2026-10-15 用户指定：执行 = gpt-6-luna(ruflo)。实测 luna 经 :7789 桥 200KB body OK
# （此前判定的 "socket hang up" 已复测为 ISP 出口间歇故障，非大小限制）。
EXECUTOR = os.environ.get("NIGHTLY_EXECUTOR", "gpt-6-luna")
TARGET_AVG = 1.0
MAX_ROUNDS = int(os.environ.get("NIGHTLY_MAX_ROUNDS", "20"))
MAX_SUBMITS = int(os.environ.get("NIGHTLY_MAX_SUBMITS", "30"))
STALL_LIMIT = int(os.environ.get("NIGHTLY_STALL_LIMIT", "4"))
# ★ 无人值守安全网（2026-10-15 夜）：
#   A) BEST_SNAP 保存"已知最优内核三件套"；平台均分变差超过 DECLINE_MARGIN 即自动回滚并重提交。
#      为什么必需：R22 执行体已诊断出「本地验收无法区分真修复与照抄」——第 99 列反号**也出现在
#      本地 NumPy golden 对比中**，所以本地 gate 全绿并不代表平台不掉分；而平台是 latest 计榜，
#      一次变差提交就会覆盖 65.66%。没有这个网，无人值守 = 拿已有成绩冒险。
#   B) /tmp/nightly-watchdog 外层看门狗（bash，非本文件）负责主循环挂掉后重新拉起。
BEST_SNAP = f"{STATE}/best-snapshot"
DECLINE_MARGIN = float(os.environ.get("NIGHTLY_DECLINE_MARGIN", "0.002"))
PLAN_ATTEMPTS = int(os.environ.get("NIGHTLY_PLAN_ATTEMPTS", "3"))


def log(msg):
    line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(f"{LOGS}/orchestrator.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_loop():
    if os.path.exists(LOOP):
        with open(LOOP, encoding="utf-8") as f:
            return json.load(f)
    return {"round": 0, "submits": 0, "best_avg": 0.0, "best_pr": None, "stall": 0,
            "status": "init", "stop": False, "history": []}


def save_loop(st):
    os.makedirs(STATE, exist_ok=True)
    with open(LOOP, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)


# ★ 符号生成链关键函数（当前主攻方向的核心素材）
KERNEL_KEY_FNS = ("Dlartg", "M1DDlaed1", "M1DDlaed2", "M1DBacktransform",
                  "PostMGSAndNormalizeCols", "M1DTridiag", "M1DSolve")


def kernel_key_segments(per_fn=70, names=KERNEL_KEY_FNS):
    """按**关键函数**取材 kernel（而非死板的固定窗口）。

    为什么必须这样：实测目标函数在 L394 / L1763 / L2032，而原先的快照窗口是
    L2396–2855 ⇒ `Dlartg`/`M1DDlaed1`/`M1DDlaed2` **全部在窗口外**，planner/审核者
    看不到符号生成点，只能"猜测性修改"（R20 审核据此驳回，合理）。
    返回 (segments, index_lines)。
    """
    try:
        lines = open(f"{EIGH}/submit/code/op_kernel/linalg_eigh.cpp", encoding="utf-8").read().splitlines()
    except Exception as e:
        return [], ["[读 kernel 失败: %s]" % e]
    segs, idx = [], []
    # ★ 语句级锚点（非函数）：workspace 定量与规模分支 —— 目标含 n>128 后这些是核心素材
    try:
        hl = open(f"{EIGH}/submit/code/op_host/linalg_eigh.cpp", encoding="utf-8").read().splitlines()
    except Exception:
        hl = []
    for kw in ("wsSlots", "iFloats", "else if (n <= 128)", "needGmWs", "perCore"):
        for tag, ls in (("kernel", lines), ("host", hl)):
            for i, ln in enumerate(ls):
                if kw in ln:
                    idx.append(f"{kw}@{tag} L{i+1}")
                    body = "\n".join(f"{i+1+k}: {ls[i+k]}" for k in range(min(14, len(ls) - i)))
                    segs.append(f"[{kw} ({tag}) @ L{i+1}]\n{body}")
                    break
    for fn in names:
        # 取**定义行**（含函数签名特征），避免命中注释/调用点
        cand = None
        for i, ln in enumerate(lines):
            if fn in ln and ("inline" in ln or "void" in ln or "LocalTensor" in ln) \
               and not ln.strip().startswith("//"):
                cand = i
                break
        if cand is None:
            for i, ln in enumerate(lines):
                if fn in ln:
                    cand = i
                    break
        if cand is None:
            continue
        idx.append(f"{fn} @ L{cand+1}")
        body = "\n".join(f"{cand+1+k}: {lines[cand+k]}" for k in range(min(per_fn, len(lines) - cand)))
        segs.append(f"[{fn} @ L{cand+1}]\n{body}")
    return segs, idx


def read_kernel_snapshot(max_chars=20000):
    """读当前 kernel 关键段（★ P0-1 修复：旧版切出 11295 字符却只给 planner 前 6000，
    而前 6000 只覆盖「头部 60 行 + 一个中段函数」，正好漏掉 n>128 守卫所在的
    入口/保护/分段区。现在把入口/守卫段提到最前，且不再被 6000 截断。"""
    p = f"{EIGH}/submit/code/op_kernel/linalg_eigh.cpp"
    try:
        with open(p, encoding="utf-8") as f:
            src = f.read()
    except Exception as e:
        return f"[读 kernel 失败: {e}]"
    lines = src.splitlines()
    total = len(lines)
    head = "\n".join(lines[:80])
    segs, idx_lines = kernel_key_segments()
    # 入口/守卫段（真实锚点：kernel 里**没有** `n > 128` 字面守卫）
    idx = None
    anchors = ("KernelLinalgEigh<DT_A>::Process()", ">::Process()",
               "iFloats", "wsSlots", "else if (n <= 128)")
    for a in anchors:
        for i, ln in enumerate(lines):
            if a in ln:
                idx = i
                break
        if idx is not None:
            break
    if idx is None:
        idx = max(0, total - 320)
    lo = max(0, idx - 40)
    hi = min(total, idx + 200)
    entry = "\n".join(f"{i+1}: {lines[i]}" for i in range(lo, hi))
    host = ""
    try:
        with open(f"{EIGH}/submit/code/op_host/linalg_eigh.cpp", encoding="utf-8") as f:
            host = f.read()
    except Exception:
        pass
    out = (f"[kernel 文件共 {total} 行]\n"
           f"[关键函数索引] {' | '.join(idx_lines)}\n\n"
           f"[kernel 头 60 行]\n" + "\n".join(lines[:60]) + "\n\n"
           f"[★ 符号生成链关键段]\n" + ("\n\n".join(segs))[:13000] + "\n\n"
           f"[入口/守卫/分段区 第 {lo+1}-{hi} 行]\n{entry}\n\n"
           f"[host tiling 全文]\n{host}")
    return out[:max_chars]


def read_recent_changelog(max_chars=10000):
    """★ P0-1：CHANGELOG **最新**条目在文件尾部。旧版 read_platform_doc 读开头
    6000 字符，读到的是 2026-10-14 那批最旧记录 ⇒ planner 看不到 R12 提分成功。"""
    try:
        with open(f"{EIGH}/CHANGELOG.md", encoding="utf-8") as f:
            s = f.read()
    except Exception as e:
        return f"[读 CHANGELOG 失败: {e}]"
    return s[-max_chars:]


def read_brief(max_chars=26000):
    """★ P0-1：brief 全文（20731 字符），旧版根本不注入（ctx['doc'] 是死代码）。"""
    try:
        with open(f"{EIGH}/dynamic-task-brief-current.md", encoding="utf-8") as f:
            s = f.read()
    except Exception as e:
        return f"[读 brief 失败: {e}]"
    return s[:max_chars]


# ---------------- P0-2 记忆库（ledger）----------------
def load_ledger():
    try:
        with open(LEDGER, encoding="utf-8") as f:
            return f.read()
    except Exception:
        return ""


def dir_fingerprint(direction):
    """方向指纹：归一化（去空白/标点/大小写）后取 md5 前 8 位。
    目的：让"同一方向连试 8 轮"在机器上可见 → 硬去重。"""
    import hashlib
    s = re.sub(r'[\s`*_\-—>（）()\[\]{}:：,，。.、;；"\'/\\]+', '', (direction or "").lower())
    # 只取前 220 字符做指纹：方案开头通常是"改哪个文件/哪一段"，尾部是细枝末节
    return hashlib.md5(s[:220].encode("utf-8")).hexdigest()[:8]


def ledger_entries():
    """解析 ledger.md 的 `### R<n>` 条目，返回 [{round, family, dir, fp, verdict, tried, note}]（新→旧）。"""
    txt = load_ledger()
    if not txt:
        return []
    ents = []
    cur = None
    for ln in txt.splitlines():
        # ★ 支持轮号后缀（R20a / R19b…）：同一次 loop 轮号可能有多次尝试
        #   ⚠️ 不能用 `\b` 收尾 —— "R19b" 中 `19` 与 `b` 之间无词边界，会整条漏解析，
        #   并把该条字段错误覆盖进上一条（实测踩过）。
        m = re.match(r'^###\s+R(\d+)([a-z]*)\s*(.*?)\s*$', ln)
        if m:
            if cur:
                ents.append(cur)
            n = int(m.group(1)); sfx = m.group(2)
            cur = {"round": n, "rid": f"R{n}{sfx}", "title": (m.group(3) or "").strip(),
                   "family": "", "dir": "", "fp": "", "verdict": "", "tried": None, "note": ""}
            continue
        if cur is None:
            continue
        if ln.startswith("- 方向族:"):
            cur["family"] = ln.split(":", 1)[1].strip()
        elif ln.startswith("- 方向:"):
            cur["dir"] = ln.split(":", 1)[1].strip()
            mfp = re.search(r'fp=([0-9a-f]{8})', cur["dir"])
            if mfp:
                cur["fp"] = mfp.group(1)
        elif ln.startswith("- 判定:"):
            cur["verdict"] = ln.split(":", 1)[1].strip()
        elif ln.startswith("- 已执行:"):
            cur["tried"] = (ln.split(":", 1)[1].strip() == "是")
        elif ln.startswith("- 证据:"):
            cur["note"] = ln.split(":", 1)[1].strip()
    if cur:
        ents.append(cur)
    return list(reversed(ents))


def norm_family(f):
    """族名归一化：小写、去空白/连字符/下划线。`MGS-full-orthogonalization` ≡ `mgsfullorthogonalization`。"""
    return re.sub(r'[^a-z0-9]+', '', (f or "").lower())


def denied_families():
    """★ 已否证/已执行的**方向族**集合 —— 语义级去重，取代失效的整段文本 hash。

    为什么必须用族而不是文本指纹：实测 R11–R19 八轮方向文本 → 八个不同 md5（零碰撞），
    措辞每轮都变（`inv_norm` / `invNorm` / `norm_sq` / `normSq`），整段 hash 门**必然失效**。
    而族名由 planner 显式声明（LLM 天然会归类），跨措辞稳定。
    实测口径：`MGS-full-orthogonalization` 覆盖 R13–R19 共 7 轮失败；R12 的
    `MGS-normalize-only`（只归一化、不做全列正交化）**是成功的那次**，必须分族。
    """
    out = {}
    for e in ledger_entries():
        fam = norm_family(e.get("family"))
        if not fam:
            continue
        # ★ 封族依据 = **证据内容里的否证标记**，而非 verdict 类型。
        #   为什么不能机械按 `tried` 封：R22 是 `no-change`，但它是高质量的**负结果**
        #   （"现有只读对拍无法定位错误行 ⇒ 需更强定位手段"），方向本身正指向基准 A，
        #   机械封死会把唯一正确方向永久封掉。反之 R13–R15 虽是 no-change（执行体拒绝
        #   执行），其方向确已被审核数学驳回 + 任务书明确禁止 ⇒ 应在证据里标 ❌ 后封死。
        #   ⇒ 由**回填/追加时写入的证据**决定，人可随时修正台账。
        if e.get("verdict") == "improved":
            continue                      # 成功族永不封死
        if FORBID_TAG in (e.get("note") or ""):
            out.setdefault(fam, []).append(e.get("rid") or ("R%d" % e["round"]))
    return out


def seen_fingerprints():
    """整段文本指纹（**辅助**）。实测跨措辞零碰撞 ⇒ 仅用于捕捉逐字重复提交，
    主力去重靠 `denied_families()`（族级）。两者取并集。"""
    out = set()
    for e in ledger_entries():
        if not e.get("fp"):
            continue
        if e.get("verdict") == "improved":      # 成功过的逐字方向同样不封死
            continue
        if FORBID_TAG in (e.get("note") or ""):  # 同口径：只认证据里的否证标记
            out.add(e["fp"])
    return out


def family_block():
    """给 planner 的"已知方向族"清单（已否证 = 硬约束）。"""
    denied = denied_families()
    allf = {}
    for e in ledger_entries():
        fam = norm_family(e.get("family"))
        if fam:
            allf.setdefault(fam, {"raw": e.get("family"), "rounds": [], "denied": False})
            allf[fam]["rounds"].append(e.get("rid") or ("R%d" % e["round"]))
            if fam in denied:
                allf[fam]["denied"] = True
    if not allf:
        return "（尚无方向族记录）"
    lines = []
    def _rnum(x):
        return int(re.sub(r"\D", "", str(x)) or 0)
    for fam, v in sorted(allf.items(), key=lambda kv: -max(_rnum(x) for x in kv[1]["rounds"])):
        rs = ",".join(sorted(v["rounds"], key=lambda x: (int(re.sub(r"\D", "", x) or 0), x)))
        tag = "❌已否证·禁止再提" if v["denied"] else "已尝试"
        lines.append(f"- `{v['raw']}` [{tag}] 轮次: {rs}")
    return "\n".join(lines)


def ledger_block(max_entries=24, max_chars=7000):
    """给 planner 的"历史台账"块：已尝试方向 + 判定 + 否证项（硬约束）。"""
    ents = ledger_entries()[:max_entries]
    if not ents:
        return "（台账为空：这是首轮）"
    lines = []
    for e in ents:
        flag = "❌已否证" if FORBID_TAG in (e.get("note") or "") or "reject" in (e.get("verdict") or "").lower() else e.get("verdict") or "?"
        lines.append(f"- R{e['round']} fp={e.get('fp') or '--------'} [{flag}] {(e.get('dir') or '')[:150]}"
                     + (f" | {e['note'][:120]}" if e.get("note") else ""))
    txt = "\n".join(lines)
    return txt[:max_chars]


def append_ledger(round_no, plan, rec, verdict):
    """★ P0-2：每轮追加一条结构化记忆。这是"跟随循环不断更新"的记忆本体。"""
    os.makedirs(HERE, exist_ok=True)
    d = (plan or {}).get("direction") or "(无方向)"
    fp = dir_fingerprint(d)
    sub = rec.get("submit") or {}
    note_bits = []
    if rec.get("err"):
        note_bits.append(str(rec["err"])[:160])
    if verdict == "rejected":
        # ★ 关键信息：为什么没进入 P4 —— 是审核驳回，还是指纹去重
        br = (rec.get("adjudication") or {}).get("reason") or rec.get("blocked_by") or "-"
        note_bits.append("未进入 P4（%s）：%s" % (rec.get("blocked_by") or "-", str(br)[:200]))
    elif verdict == "no-change":
        note_bits.append("执行体未产出有效修改（改了又回退 / 拒绝执行）")
    if sub.get("err"):
        note_bits.append("提交: " + str(sub["err"])[:120])
    if sub.get("avg") is not None:
        note_bits.append("平台均分=%.4f" % sub["avg"])
    if rec.get("platform_truth"):
        note_bits.append("平台真值=%.4f" % rec["platform_truth"]["avg"])
    if rec.get("verify") and not rec["verify"].get("ok"):
        note_bits.append("本地 gate 不过")
    # `已执行`：区分"真的进过 P4"与"被拦下"。**必须包含 `no-change`** ——
    # 它虽然没改动代码，但确实占了一整轮执行会话，正是"同一方向连试 N 轮"的主要形态。
    # 只有 `rejected`（未进 P4）与 `planner-fail`/`exception`（中途崩）不算。
    tried = verdict in ("improved", "no-gain", "no-change", "verify-fail", "submit-unresolved")
    note = "; ".join(note_bits)
    ts = datetime.now().isoformat(timespec="seconds")
    fam = (plan or {}).get("family") or ""
    block = (f"\n### R{round_no}\n"
             f"- 时间: {ts}\n"
             f"- 方向族: {fam}\n"
             f"- 方向: {(d or '').strip()[:400]}  fp={fp}\n"
             f"- 判定: {verdict}\n"
             f"- 已执行: {'是' if tried else '否'}\n"
             f"- 证据: {note or '(无)'}\n")
    new = not os.path.exists(LEDGER)
    with open(LEDGER, "a", encoding="utf-8") as f:
        if new:
            f.write("# eigh 夜间迭代 · 方向台账（自动追加 · P1 必读）\n\n"
                    "> 用途：让 planner 看到**已经试过什么、结果如何**，杜绝重复投入。\n"
                    "> 规则：`❌已否证` 的方向进入硬去重门 —— 指纹相同则本轮直接打回重规划。\n")
        f.write(block)
    try:
        import memory_hub as _mh
        _mh.ingest_round(round_no, {"family": fam, "direction": d}, {"note": note}, verdict)
    except Exception:
        pass
    return fp


# ---------------- P1 planner ----------------
def pivot_hint(st):
    """连续零增益时给 planner 的换向提示。

    为什么需要：族级门只能拦住"已试过的族"，拦不住"在同一族内换措辞反复试"。
    实测（R13–R19）7 轮全在同一族内打转 ⇒ 零增益。这里在 stall 爬到 STALL_LIMIT
    之前就主动要求换族，并把"缺什么证据"作为可选产出，避免整夜空转。
    """
    n = (st or {}).get("stall", 0)
    if n < PIVOT_AT:
        return ""
    return f"""
## ⚠️ 连续 {n} 轮零增益（pivot 提示 · 必须换向）
近期方向均未带来平台增益。本轮请**换一个方向族**，并至少考虑其中一项：
- 依据「尚未使用的证据」：真机 probe 报告、模拟器与真机行为差异、平台逐位 pr 的**分布形态**
- 明确写出你**需要什么额外证据/工具**才能定位（允许 direction 就是"申请某种证据"）
- 严禁重复台账中任何已尝试 / 已否证的族（含同族换措辞）
"""


def p1_plan(st, ctx, prior_critiques=None, attempt=1):
    crit_block = ""
    if prior_critiques:
        lines = []
        for m, c in prior_critiques.items():
            lines.append(f"- [{m} · {c.get('verdict')}] {c.get('text','')[:700]}")
        crit_block = f"""
## ★ 上一版方案被批评者否决，本轮必须修复以下问题（这是硬约束）
{chr(10).join(lines)}
"""

    pivot_block = pivot_hint(st)
    mem_ctx = ""
    try:
        import memory_hub as _mh
        mem_ctx = "\n" + _mh.retrieve_context("eigh 当前基线 已排除路线 未解问题 下一步任务书", top_k=8) + "\n"
    except Exception:
        pass
    score_pr = st.get("best_pr") or BASELINE_EFFECTIVE_PR
    score_avg = sum(score_pr) / 12 * 100
    prompt = f"""你在协助一个 CANN 算子竞赛（cannjudge.cn，eigh 特征值分解）的夜间自动迭代。
{mem_ctx}
## 当前平台成绩（真值：平台接口回写 / R12 已计分基线）
- 12 个 testcase 逐位 precision_ratio(pr) = {score_pr}
- 均分 = {score_avg:.2f}%     目标 = 12/12 全部 pr=1.0
- tc2/tc5/tc8/tc11（n=256/200）当前为 0：n>128 走**占位路径**（dstedc 分治段未跑）
  ⇒ 要做的是**实现真正的 GM workspace 路径**（不是修精度）。

## ★★★ 历史台账（已试过 / 已否证 · **禁止重复**）
{ctx.get('ledger') or '（台账为空）'}

## ★★ 已知方向族（族级去重 · ❌ 标记的**禁止再提**）
{family_block()}

## ★★★ 任务书全文（含「补充一~十」历次主控结论 · 必读）
{ctx.get('brief') or '（读不到 brief）'}

## CHANGELOG 最新条目（真正的最新在文件尾部）
{ctx.get('changelog') or '（读不到 CHANGELOG）'}

## 上一轮执行体的报告（它实际做了什么 / 为什么没做）
{ctx.get('prior_report') or '（无）'}

## 当前 kernel 关键段（入口/守卫/分段区已置顶；host 全文）
{ctx.get('kernel') or ''}
{crit_block}
{pivot_block}
## 硬约束（方案必须满足，否则会被否决）
0. **★★★ 目标：12/12 全 PASS**（用户 2026-10-15 夜明确要求）。当前 8/12 有分：
   `[1.0, 0.9336, 0, 1.0, 0.9997, 0, 1.0, 0.9453, 0, 1.0, 1.0, 0]`
   ⇒ 两类工作，按优先级：
   (a) **n=128 的 0.9336/0.9453 → 1.0**（两个 tc）：属于符号/数值根因（见约束 1）。
   (b) **n=256/200 的 4 个 0 分点：允许、且必须做「真正的 n>128 GM workspace 路径」**。
   ⚠️ 口径纠正（2026-10-15 夜**本机实测**，推翻旧结论）：
      · 旧说法「n>128 被保护 return / 是禁区」**不准确**。真实结构是：
        kernel `iFloats=(n<=128)?(6*(n+8)):8` 与 `else if (n <= 128)`，
        host `needGmWs=(n>50 && n<=128)` ⇒ **n>128 走占位路径，dstedc 分治段根本没跑**。
      · 实测 n=128 → `pr_V=1.000000 mism=0/16384 λ_relmax=3.3e-07` **PASS**；
        n=200 → `pr_V=0.054225 λ_relmax=1.000`；n=256 → `pr_V=0.062851 λ_relmax=1.000`
        ⇒ **特征值相对误差 100%**（结果是错的，不是精度问题，也不是崩溃）。
      · 旧「放开守卫 ⇒ 12 case 全 Fail」的实验**只放开了守卫、没实现路径**，故全塌。
      · ⇒ 正解不是"别碰"，而是"**真正实现，且与 n≤128 隔离**"：机制已在 n≤128
        验证 PASS，属**工程扩展而非原理突破**。
   ⚠️ **改 n>128 时的三条隔离要求**（否则会打坏现有 8 个点）：
      ① host 侧 workspace 按 (n,batch) **重新定量**（现公式 6n²+12n+128 槽 ×2 float
         仅为 50<n≤128 标定；n=256 无界申请会请求约 606MB，必须重算并做上界保护）
      ② kernel 侧 `iFloats` / 分段布局 / `else if (n<=128)` 分支**都要按 n 重定**
      ③ **必须在本地仿真对 n=16/25/50/64/128 全跑一遍**确证无回归后，才允许提交
1. **★★ 必须以最新任务书为准**：任务书「补充九/十」已给出**唯一硬验收目标 = 基准 A**
   （`n=100 batch=1 uplo=0 seed=12345`），并已把损坏**逐段探针收敛到 `M1DDlaed1` 内部**
   （`k<n` 的 deflation 分支）。修法方向 = **在生成点修符号**（`M1DDlaed1`→`dlaed3`→
   `M1DBacktransform`→`ormtr`），与蓝本 `work/dstedc/dstedc_lapack.py` **逐值对拍第 99 列**。
   ⚠️ `dlartg` 必须用 LAPACK 3.10+ 精确公式（`d=√(f²+g²)`→`c=|f|/d`→`r=SIGN(d,f)`→`s=g/r`）；
   "先除 max 再算"的缩放写法舍入不同 ⇒ 临界时符号翻转（曾是整链残差主因）。
2. **★★★ 两条已否证的线（硬约束，禁止再提）**：
   - **`mgs-full-orthogonalization`**（对**全体特征向量列**做 Gram-Schmidt 正交化 / 无条件全列 MGS）：
     R13–R19 连续 7 轮失败 + 审核连续 8 次从数学上驳回（跨不同特征值投影会破坏 `AV=VΛ`）。
   - **`sign-flip-in-postprocess`**（在后处理里硬翻转符号 / 事后符号规范化）：任务书明确禁止；
     历史已验证 3 条规范化规则全败（n=26 的翻转模式无结构）。
   ✅ **允许**的相邻子族：`mgs-normalize-only`（**只按紧凑步长 `n` 做列归一化**，不做全列正交化）
     —— 这正是 R12 提分成功的那次（n=25→1.0、n=50→0.9997），可作为**回归保护**沿用，但不得再扩张。
2. **必须保留规模上界保护**（不得放宽 n 上界，维持现状即可）。
3. **必须给出 51..128 区间的回归保护**（现有 n=64/n=128 路径不能被破坏）。
4. **验收标准必须可本地执行**（给出具体命令 + 判据，`uplo=0`），
   且明确"本地通过不等于平台通过"。**优先直接引用基准 A 的三条判据**。

## 任务
给出**本轮唯一一个**改动方向（不要罗列多个），要求：
1. 具体到改哪个文件、哪个函数/哪一段逻辑（**若该方向与台账中已否证项同族，必须换方向**）
2. 说明预期收益（能修好哪几个 tc / 能否让基准 A 达标）
3. 给出**可机器验收的标准**（本地怎么判断成功）
4. 满足上面的四条硬约束

只输出 JSON:
{{"family":"方向族（kebab-case，用于跨轮去重；如 mgs-full-orthogonalization / dlaed1-sign-source / ldq-alignment）",
 "direction":"...", "file":"...", "target_tc":"...", "expected":"...", "acceptance":"...", "risk":"..."}}"""
    r = llm.call(PLANNER, prompt, max_tokens=16000, timeout=600)  # reasoning 模型需大预算
    if not r["ok"]:
        return {"ok": False, "err": r["err"], "direction": None}
    m = re.search(r'\{[\s\S]*\}', r["text"])
    if not m:
        return {"ok": False, "err": "no json", "raw": r["text"][:800], "direction": None}
    try:
        d = json.loads(m.group(0))
    except Exception as e:
        return {"ok": False, "err": f"json parse: {e}", "raw": m.group(0)[:800], "direction": None}
    d["ok"] = True
    d["_model"] = PLANNER
    d["_ms"] = r["ms"]
    d["_attempt"] = attempt

    # ---- 第二段：Gemini 补强 / 纠偏（用户 2026-10-15 指定的双段 planner）----
    if ENHANCE_PLAN:
        enh = f"""你是 AscendC（华为 CANN）高性能算子专家。下面是一份夜间迭代方案的**草案**（另一模型起草）
与硬性方向约束。请**补强并纠偏**，输出最终方案（更可执行、细节到函数/变量级）。

## ★ 本轮方向锁定（必须遵守，不得偏离）
目标 = **12/12 全 PASS**。当前 8/12 有分：
`[1.0, 0.9336, 0, 1.0, 0.9997, 0, 1.0, 0.9453, 0, 1.0, 1.0, 0]` ⇒ 两类工作**都允许、都需要**：
(a) **n=64/n=128 的 0.9336/0.9453 → 1.0**（符号/数值根因），并守住 n=25=1.0 / n=50=0.9997；
(b) **n=256/200 的 4 个 0 分点：允许、且必须做「真正的 n>128 GM workspace 路径」**。
⚠️ **旧口径「禁止触碰 n>128」已作废**（2026-10-15 夜**本机实测**推翻）：
  kernel `iFloats=(n<=128)?(6*(n+8)):8` + `else if (n <= 128)`、host `needGmWs=(n>50 && n<=128)`
  ⇒ n>128 走**占位路径、dstedc 分治段未跑** ⇒ 平台 4 个点恒为 0。
  实测：n=128 `pr_V=1.000000 mism=0` PASS；n=200 `pr_V=0.0542 λ_relmax=1.000`；
        n=256 `pr_V=0.0629 λ_relmax=1.000`（λ 误差 100%）。机制已在 n≤128 验证 PASS ⇒ 属**工程扩展**。
  ⚠️ 改 n>128 必须满足三条隔离：① workspace 按 (n,batch) **重新定量 + 上界保护**
  ② kernel 的 `iFloats`/分段/`else if (n<=128)` 分支都按 n 重定 ③ 提交前**本地回归 n=16/25/50/64/128 全绿**。
⚠️ 口径纠偏：kernel 中**不存在** `n > 128` 字面守卫（R19 执行体已核实）；真实决策点是
`Process()` 内的 `wsSlots` / `iFloats` / `else if (n <= 128)`。不要引用"n>128 守卫"这一虚构结构。
⚠️ 已否证族（禁止再提）：`mgs-full-orthogonalization`（全列 Gram-Schmidt）、`two-float-fma`、
`ldq-alignment`、`dlartg-exact-givens`；
`mgs-normalize-only` 是 R12 成功族，可作回归保护但不得扩张。

## 草案
{json.dumps(d, ensure_ascii=False)[:2500]}

## 你需要做的
1. 若草案偏离上述目标，**补齐而非驳回**：
   只做 n≤128 精度、却漏掉 n>128 那 4 个 0 分点 ⇒ **补上 n>128 方案**；
   只改 n>128、却丢了现有 8 个点的回归保护 ⇒ **补上回归要求**。
   **不得**以「触碰了 n>128」为由否定草案（该理由已作废）；**不得**以"绕开 n>128 守卫"为由扣分。
2. 补强技术细节：具体到函数名/变量名/公式；点明实现时的关键陷阱（例如浮点被编译器优化掉、
   UB 余量、同步事件配对、DataCopyPad 的对齐要求等）。
3. **保持同样的 JSON 输出格式**，字段完全一致；`family` 若与草案同族则**沿用草案的值**。
4. `acceptance` 必须是**可本地执行的命令 + 判据**。

只输出 JSON（不要多余文字）:
{{"family":"方向族（kebab-case，与草案同族则沿用草案的值）",
 "direction":"...", "file":"...", "target_tc":"...", "expected":"...", "acceptance":"...", "risk":"..."}}"""
        r2 = llm.call(REVIEWER, enh, max_tokens=8000, timeout=420)
        if r2.get("ok"):
            m2 = re.search(r'\{[\s\S]*\}', r2["text"])
            if m2:
                try:
                    d2 = json.loads(m2.group(0))
                    if d2.get("direction"):
                        d2["ok"] = True
                        # ★ family 必须保住：d2 会整体取代草案 d，而 enhance 常省略该字段
                        #   ⇒ 若不回落，族级去重在双段 planner 路径上静默失效
                        if not d2.get("family"):
                            d2["family"] = d.get("family")
                        d2["_model"] = PLANNER + "+" + REVIEWER
                        d2["_draft_direction"] = (d.get("direction") or "")[:300]
                        d2["_ms"] = r["ms"] + (r2.get("ms") or 0)
                        d2["_attempt"] = attempt
                        log("P1 enhance by %s ok (draft+enhance, %dms)" % (REVIEWER, d2["_ms"]))
                        return d2
                except Exception as e:
                    log(f"P1 enhance parse fail: {e}")
        log("P1 enhance unavailable → 用 dsv41 草案")
    return d


# ---------------- P2 critics ----------------
def p2_critique(st, plan, ctx):
    base = f"""你是独立批评者，评审一个 CANN eigh 算子的夜间迭代方案。**只看方案本身，不要参考他人意见。**

## 方案（planner 产出）
{json.dumps(plan, ensure_ascii=False, indent=1)}

## 已知现状（**以任务书为准**，勿臆测 kernel 结构）
- tc2/5/8/11（n=256/200）当前 0 分：n>128 走**占位路径** ⇒ 须实现真正的 GM workspace 路径。
  本机实测：n=200 λ_relmax=1.000、n=256 λ_relmax=1.000 ⇒ **特征值完全没算对**。
  这不是精度问题、也不是「跑通也零收益」，而是**缺一条规模路径**（机制已在 n≤128 验证 PASS）。
- 真实决策点：`Process()` 内 `wsSlots`（n>50 才申请 workspace）/ `iFloats` / `else if (n <= 128)`。
  ⚠️ **不存在** `n > 128` 字面守卫（R19 执行体已核实源码）—— 不要据它给方案扣分。
- 本地仿真全绿≠平台通过（平台真机 bf16 中间精度 + 24 核并行切片，比本地严苛 2~4 倍）。

## 约束
- 48 核 AIV，每核 UB 约 188KB；GM workspace 当前仅 50<n≤128 申请
- 提交上限 50 次/天，本地验收优先；验收口径**只用 `uplo=0`**（`uplo=1` 是 harness 假阳性）
- 已否证族禁止再提：`mgs-full-orthogonalization` / `two-float-fma` / `ldq-alignment`

## 你的任务
指出这个方案的**具体缺陷**（至少 1 条），并判断它是否值得执行。输出简洁（300 字内），要点式。
最后一行必须是: VERDICT=PASS 或 VERDICT=REJECT"""
    out = {}
    # 并行调用三个批评者（顺序会因 glm 慢而拖长整轮）
    from concurrent.futures import ThreadPoolExecutor

    # luna 走桥的 responses 转换，大 body 易 socket hang up；给短超时，失败即标 UNKNOWN
    # （批评者是 advisory，单路失败不应阻塞整轮）
    _short = {"gpt-6-luna": 150}

    def _one(c):
        r = llm.call(c, base, max_tokens=8000, timeout=_short.get(c, 600))
        verdict = "UNKNOWN"
        if r["ok"]:
            mv = re.search(r'VERDICT\s*=\s*(PASS|REJECT)', r["text"])
            verdict = mv.group(1) if mv else "UNKNOWN"
        return c, {"ok": r["ok"], "text": r["text"][:2000], "verdict": verdict, "err": r["err"]}

    with ThreadPoolExecutor(max_workers=len(CRITICS)) as pool:
        for c, res in pool.map(_one, CRITICS):
            out[c] = res
    return out


# ---------------- P3 裁决 ----------------
def p3_review(st, plan, critiques):
    """P3 审核（Gemini 4，google 原生协议）。返回 dict 或 None（失败时由调用方 fallback）。
    纪律：该模型数据会用于训练 ⇒ 只发算子方案/批评意见，不含任何凭据或敏感原文。"""
    crit_txt = "\n".join(
        f"- {k}: {v.get('verdict','')} {((v.get('text') or '')[:1200])}"
        for k, v in (critiques or {}).items())
    # ★ 代码级审核素材：过去给的是「规模守护/UB 分配」段，与当前目标（符号生成点）
    #   完全错位 —— 审核者拿不到 dlartg / M1DDlaed1 / M1DBacktransform 就无法做代码级审核。
    #   现在改为按**符号生成链**的函数位置取材（只发算子代码，符合该模型训练条款）。
    code_ctx = ""
    try:
        segs, idx_lines = kernel_key_segments(per_fn=55)   # ★ 与 planner 共用同一取材逻辑
        code_ctx = ("\n\n## 当前 kernel 符号生成链关键段（按函数取材）\n"
                    "函数索引: " + " | ".join(idx_lines) + "\n```cpp\n"
                    + ("\n\n".join(segs))[:7000] + "\n```")
    except Exception as _e:
        code_ctx = ""

    prompt = f"""你是 CANN eigh 算子（对称矩阵特征分解，AscendC kernel）夜间迭代的独立审核者。
下面是本轮「方案」与批评者意见，以及当前代码关键段。请做**代码级**审核：
判断方案是否值得进入编码执行，并给出实现约束（具体到函数/变量/行号级别）。

## 本轮唯一硬验收目标（任务书补充十 · 主控指定）
基准 A：`n=100 batch=1 uplo=0 seed=12345` → 需 `pr_V=1.000000 · 反号列=0/100 · mism=0/10000`
机制（已确证）：第 99 列是**完美特征向量、只是整体符号反**（乘 −1 后 mism 立刻归零）
⇒ 必须找**符号来源在生成点修**（`dlartg` / `M1DDlaed1`→`dlaed3`→`M1DBacktransform`→`ormtr`）。

## 审核口径纠偏（重要，避免误杀）
- kernel 中**不存在** `n > 128` 字面守卫（R19 执行体已核实源码）。真实决策点是
  `wsSlots` / `iFloats` / `else if (n <= 128)`。**不得**以"未处理 n>128 守卫"为由 REJECT。
- 已否证族（禁止放行）：`mgs-full-orthogonalization`（全列 Gram-Schmidt，跨不同特征值投影破坏 AV=VΛ）、
  `two-float-fma`（R11 已否证：属越界/错位类非精度类）、`ldq-alignment`（tQ 仅分配 n*n，按 ldq 寻址必越界）。
- `mgs-normalize-only`（只做紧凑步长 n 的列归一化）是 R12 **成功**族，可作回归保护。

## 方案
方向: {plan.get('direction')}
验收标准: {plan.get('acceptance')}
风险: {plan.get('risk')}

## 批评者意见
{crit_txt}{code_ctx}

## 你需要输出（严格三行，不要多余文字）
VERDICT: PASS 或 REJECT
CONSTRAINTS: 最多 3 条必须遵守的实现约束，用「;」分隔（没有就留空）
REASON: 一句话理由（若方案有致命缺陷，在此点明）
"""
    r = llm.call(REVIEWER, prompt, max_tokens=4000, timeout=300)
    if not r.get("ok"):
        log(f"P3 review: gemini 失败（{str(r.get('err'))[:120] }），fallback 到计数裁决")
        return None
    t = (r.get("text") or "").strip()
    import re as _re
    mv = _re.search(r"VERDICT\s*[:：]\s*(PASS|REJECT)", t, _re.I)
    verdict = (mv.group(1).upper() if mv else "PASS")
    mc = _re.search(r"CONSTRAINTS\s*[:：]\s*(.*)", t)
    constraints = (mc.group(1).strip() if mc else "")
    mr = _re.search(r"REASON\s*[:：]\s*(.*)", t)
    reason = (mr.group(1).strip()[:300] if mr else t[:200])
    return {"verdict": verdict, "constraints": constraints, "reason": reason, "ms": r.get("ms")}


def p3_adjudicate(st, plan, critiques):
    # 2026-10-15 (P0-4 修复)：原写法 `passed = True` 恒定放行，而 Gemini 的
    # CONSTRAINTS 又被写进 P4 任务书标成"必须遵守"⇒ 任务书自相矛盾：一边要求
    # "按方向改"，一边"禁止改这个方向"。执行体读到矛盾后选择不动 ⇒ 19 轮里
    # 10 轮 no-change。同时裁决权事实上失效（全否也照过）。
    #
    # 新策略（二选一，不再并存）：
    #   - 审核 PASS      ⇒ 放行，CONSTRAINTS 作为"辅助实现建议"注入（非红线）。
    #   - 审核 REJECT    ⇒ **阻塞本轮**，把 REJECT 理由作为反馈进入 replan；
    #     replan 耗尽仍 REJECT ⇒ 记 `rejected`（planner 连续产出被驳回方案，
    #     属真实信号，不再当作"可以放行"）。
    votes = [c["verdict"] for c in critiques.values()]
    npass = votes.count("PASS")
    nrej = votes.count("REJECT")
    rev = p3_review(st, plan, critiques)
    if rev is None:
        return {"passed": True, "npass": npass, "nreject": nrej, "votes": votes,
                "reviewer": "fallback", "constraints": "", "verdict": "UNKNOWN",
                "reason": f"critics {npass}PASS/{nrej}REJECT (审核不可用 ⇒ 仅凭批评者意见放行)"}
    # ★ 2026-10-15 夜（无人值守改造）：REJECT **不再阻塞本轮**。
    #   实测代价：R20 三轮（P1→P2→P3）全部 REJECT ⇒ 0 产出、白烧 3 轮 planner+critics。
    #   无人值守的最低目标是"能推进"，而不是"严格守门"。而真正的守门职责已由
    #   **族级硬去重**（denied_families，拦已试过并失败的族）承担 —— 它比 LLM 审核
    #   更精准（依据台账证据，而非当场判断）。故审核降为"强 advisory"：
    #   REJECT 理由仍注入 P4 任务书，但标注"若采纳需给出反证"。
    advisory = (rev["verdict"] == "REJECT")
    return {"passed": True, "npass": npass, "nreject": nrej, "votes": votes,
            "reviewer": REVIEWER, "verdict": rev["verdict"], "constraints": rev["constraints"],
            "reason": f"gemini {rev['verdict']}: {rev['reason']}",
            "advisory": advisory,
            "block_reason": rev["reason"] if advisory else ""}


# ---------------- P4 execute ----------------
def snapshot(round_no):
    """执行前快照（回滚点）。返回备份目录。"""
    import shutil
    bdir = f"{ROUNDS}/round-{round_no}-pre"
    os.makedirs(bdir, exist_ok=True)
    for src, name in ((f"{EIGH}/submit/code/op_kernel/linalg_eigh.cpp", "linalg_eigh_kernel.cpp"),
                      (f"{EIGH}/submit/code/op_host/linalg_eigh.cpp", "linalg_eigh_host.cpp"),
                      (f"{EIGH}/submit/code/op_kernel/linalg_eigh_tiling.h", "linalg_eigh_tiling.h")):
        shutil.copy2(src, f"{bdir}/{name}")
    return bdir


def rollback(bdir):
    """回滚 submit/code 到快照。"""
    import shutil
    S = f"{EIGH}/submit/code"
    for name, dst in (("linalg_eigh_kernel.cpp", f"{S}/op_kernel/linalg_eigh.cpp"),
                      ("linalg_eigh_host.cpp", f"{S}/op_host/linalg_eigh.cpp"),
                      ("linalg_eigh_tiling.h", f"{S}/op_kernel/linalg_eigh_tiling.h")):
        p = f"{bdir}/{name}"
        if os.path.exists(p):
            shutil.copy2(p, dst)
    return True


# ---------------- ★ 无人值守安全网 A：变差自动回滚 + 重提交 ----------------
SNAP_FILES = (("linalg_eigh_kernel.cpp", "op_kernel/linalg_eigh.cpp"),
              ("linalg_eigh_host.cpp", "op_host/linalg_eigh.cpp"),
              ("linalg_eigh_tiling.h", "op_kernel/linalg_eigh_tiling.h"))


def snapshot_best(force=False):
    """把当前 submit/code 存为 best 快照（幂等：已存在则不覆盖，除非 force）。"""
    import shutil
    S = f"{EIGH}/submit/code"
    if os.path.exists(f"{BEST_SNAP}/linalg_eigh_kernel.cpp") and not force:
        return False
    os.makedirs(BEST_SNAP, exist_ok=True)
    for name, rel in SNAP_FILES:
        src = f"{S}/{rel}"
        if os.path.exists(src):
            shutil.copy2(src, f"{BEST_SNAP}/{name}")
    log(f"best 快照已建立: {BEST_SNAP}")
    return True


# ---------------- ★ 分数档案（用户要求：保留多份高分版本作为基线）----------------
SCORES = f"{HERE}/scores"
KEEP_TOP = int(os.environ.get("NIGHTLY_KEEP_TOP", "8"))


def _kernel_hashes():
    import hashlib
    out = {}
    for name, rel in SNAP_FILES:
        try:
            out[name] = hashlib.md5(open(f"{EIGH}/submit/code/{rel}", "rb").read()).hexdigest()[:12]
        except Exception:
            out[name] = None
    return out


def _score_tag(round_no, avg, sid):
    return "R%s_avg%.4f_%s" % (round_no, avg, (sid or "nosid")[:8])


def archive_score(st, rec, truth):
    """把本轮平台成绩 + 内核三件套归档到 scores/。

    ★ 为什么必须有（用户 2026-10-15 夜明确要求"保留一些高分版本备份作为基线，
    防止意外掉分"）：`best-snapshot` 只有**一份**且只在 `improved` 时刷新 ——
    碰到"平台抖动 / 中性同分 / 安全网回滚"等情形，旧的高分版本就被覆盖掉了，
    没有可回溯的参照。scores/ 保留**多份带内核副本**的历史档案：可审计、可逐份恢复。
    """
    if not (truth and truth.get("ok")):
        return None
    avg = truth["avg"]
    sid = truth.get("sid")
    rn = st.get("round")
    h = _kernel_hashes()
    tag = _score_tag(rn, avg, sid)
    if os.path.isdir(f"{SCORES}/{tag}"):
        return None                                  # 幂等
    # 同分同内核（不同轮）不重复归档，避免几十份同内容
    for m in list_scores():
        if abs((m.get("avg") or -1) - avg) < 1e-9 and \
           (m.get("hashes") or {}).get("linalg_eigh_kernel.cpp") == h.get("linalg_eigh_kernel.cpp"):
            return None
    import shutil
    d = f"{SCORES}/{tag}"
    os.makedirs(d, exist_ok=True)
    for name, rel in SNAP_FILES:
        src = f"{EIGH}/submit/code/{rel}"
        if os.path.exists(src):
            shutil.copy2(src, f"{d}/{name}")
    meta = {"tag": tag, "round": rn, "avg": avg, "prs": truth.get("prs"),
            "sid": truth.get("sid"), "plat_status": truth.get("plat_status"),
            "ts": datetime.now().isoformat(timespec="seconds"), "hashes": h,
            "verdict": rec.get("verdict"), "family": rec.get("family")}
    with open(f"{d}/meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    log(f"★ 分数档案已归档 {tag}（avg={avg:.4f} prs={truth.get('prs')}）")
    _prune_scores()
    return d


def list_scores():
    """按 avg 降序返回全部分数档案 meta。"""
    if not os.path.isdir(SCORES):
        return []
    out = []
    for n in sorted(os.listdir(SCORES)):
        try:
            out.append(json.load(open(f"{SCORES}/{n}/meta.json", encoding="utf-8")))
        except Exception:
            pass
    return sorted(out, key=lambda m: -(m.get("avg") or 0))


def _prune_scores():
    """只保留分数最高的 KEEP_TOP 份（同分保留最早那份），避免磁盘无限增长。"""
    ms = list_scores()
    if len(ms) <= KEEP_TOP:
        return
    import shutil as _sh
    drop = ms[KEEP_TOP:]
    for m in drop:
        t = m.get("tag")
        if t:
            _sh.rmtree(f"{SCORES}/{t}", ignore_errors=True)
            log(f"分数档案修剪: 移除 {t}（avg={m.get('avg'):.4f}）")


def restore_score(tag=None):
    """把指定（缺省=最高分）档案恢复到 submit/code，并同步刷新 best-snapshot。

    恢复后 best-snapshot 指向同一版本 ⇒ 自动回滚也会回到这个高分版本。
    """
    ms = list_scores()
    if not ms:
        log("★ 分数档案为空，无可恢复版本")
        return False
    if tag:
        m = next((x for x in ms if tag in (x.get("tag") or "")), None)
        if not m:
            log(f"★ 未找到匹配的分数档案: {tag}")
            log("   现有: " + ", ".join(x.get("tag") or "?" for x in ms))
            return False
    else:
        m = ms[0]
    d = f"{SCORES}/{m['tag']}"
    import shutil
    S = f"{EIGH}/submit/code"
    for name, rel in SNAP_FILES:
        if os.path.exists(f"{d}/{name}"):
            shutil.copy2(f"{d}/{name}", f"{S}/{rel}")
    snapshot_best(force=True)
    log(f"★ 已从分数档案恢复 {m['tag']}（avg={m['avg']:.4f} sid={m.get('sid')}）")
    return True


def restore_best():
    """从 best 快照恢复 submit/code。返回是否成功。"""
    import shutil
    S = f"{EIGH}/submit/code"
    if not os.path.exists(f"{BEST_SNAP}/linalg_eigh_kernel.cpp"):
        log("★ 安全网A：best 快照不存在 ⇒ 无法恢复")
        return False
    for name, rel in SNAP_FILES:
        p = f"{BEST_SNAP}/{name}"
        if os.path.exists(p):
            shutil.copy2(p, f"{S}/{rel}")
    log("★ 安全网A：submit/code 已恢复到 best 快照")
    return True


def revert_if_regressed(st, rec, sb, truth, before_avg):
    """平台均分变差 ⇒ 回滚到 best 并重新提交，把榜单恢复到已知最优。

    退出条件宁可保守：只在**确实拿到平台真值**且**变差超过 DECLINE_MARGIN** 时触发，
    避免因接口抖动误回滚掉一个真改进。
    """
    if not (truth and truth.get("ok")):
        return False
    new_avg = truth.get("avg")
    old_avg = before_avg or 0.0
    if new_avg is None or new_avg >= old_avg - DECLINE_MARGIN:
        return False
    log(f"★ 安全网A 触发：平台均分变差 {old_avg:.4f} → {new_avg:.4f}（阈值 {DECLINE_MARGIN}）"
        f"⇒ 回滚 best 并重新提交")
    rec["guard_triggered"] = {"before": old_avg, "after": new_avg, "margin": DECLINE_MARGIN}
    if not restore_best():
        return False
    # 重新提交（这会占用一次配额，但是必要的：平台是 latest 计榜，不回滚就丢了最优成绩）
    st["submits"] += 1
    sb2 = submit.full(maxwait=900)
    rec["guard_resubmit"] = {"ok": sb2.get("ok"), "stage": sb2.get("stage"),
                             "sid": sb2.get("sid"), "err": sb2.get("err")}
    t2 = None
    try:
        t2 = submit.platform_pr()
    except Exception as e:
        log(f"安全网A：恢复后校验失败 {e!r}")
    if t2 and t2.get("ok"):
        rec["guard_recheck"] = {"sid": t2["sid"], "avg": t2["avg"], "prs": t2["prs"]}
        log(f"★ 安全网A 完成：榜单已恢复到 {t2['avg']:.4f}（sid={t2['sid']}）")
    else:
        log("★ 安全网A 警告：恢复后未能确证榜单（请人工核对 work/nightly/rounds/）")
    return True


def p4_execute(st, plan, ctx, round_no, critiques=None, review=None):
    """建 ruflo 会话 + luna，投任务书（文件投递，规避 content_filter），等 settle。"""
    review_verdict = (review or {}).get("verdict", "-")
    review_constraints = (review or {}).get("constraints") or "（无）"
    if (review or {}).get("advisory"):
        review_head = "⚠️ 审核强烈反对（Gemini %s · advisory，非红线）" % review_verdict
        review_note = (
            "审核给出上述反对理由。**你有权推进**，但必须在报告里**说明你如何规避该风险**。\n"
            "⚠️ **优先做小步、可回滚的改动**（哪怕只改一处、只动一个分支、只加一段日志）——"
            "`no-change`（一行不改）是本循环**最差**的结果：它既不产生信息也不推进。\n"
            "⚠️ 若确实无法安全改动代码，本轮**必须产出一份可复用的诊断证据**（不是只写「无法定位」）："
            "例如把某函数的输入/输出逐值 dump 成文件、把失配定位到**具体行号**、给出一个最小反例输入、"
            "或写出一份「下一步需要什么证据」的可执行清单。**证据也要落盘**并在报告里给出路径。"
            "⚠️ 不得修改测试脚本/工作台资产来凑绿（判据必须以真实 kernel 行为为准）。")
    else:
        review_head = "审核意见（Gemini %s · 已放行）" % review_verdict
        review_note = (
            "以上为实现建议。若与上面的方向冲突，以「能达成 12/12 判据（基准 A + n>128 形状）」为准；"
            "**但不得修改测试脚本/资产来凑绿**。")
    brief = f"""# 夜间迭代任务书 · 第 {round_no} 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: {EIGH}

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = {st.get('best_pr') or BASELINE_EFFECTIVE_PR}，均分 {(sum(st['best_pr'])/12*100 if st.get('best_pr') else sum(BASELINE_EFFECTIVE_PR)/12*100):.2f}%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: n>128 走**占位路径**（kernel `iFloats=(n<=128)?(6*(n+8)):8` + `else if (n <= 128)`；
  host `needGmWs=(n>50 && n<=128)`）⇒ dstedc 分治段根本没跑。**不存在**字面 return 守卫。

## ★ 历史台账（已试过 / 已否证 · 禁止重复；详见 work/nightly/ledger.md）
{ledger_block(14, 3500)}

## ★★ 已知方向族（❌ 标记的**禁止再提**）
{family_block()}

## ★ 本轮唯一硬验收目标（任务书补充十 · 主控指定）
基准 A：`n=100 batch=1 uplo=0 seed=12345`
```bash
cd {EIGH}
rm -rf /tmp/dstedc_sim_build && OUT=/tmp/dstedc_sim_build bash work/dstedc/sim/run.sh 100 1 0 12345
PYTHONPATH=/home/wzh/go/pylibs python3 work/dstedc/sim/check_sim.py /tmp/dstedc_sim_build/sim_out.txt
```
判据（三条全中才算过）：`pr_V=1.000000` · `反号列=0/100` · `mism=0/10000`
（当前实测：`pr_V=0.990100 mism=99/10000 反号列=1[99]`；第 99 列是**完美特征向量、只是整体符号反**。）

## 若本轮改 n>128（用户目标 12/12，允许且需要）

### ★★★ 已由执行体（R31）核实的关键硬墙 —— 不要每轮重新发现
`Process()` 在**读取 A / 组装 `A_eff` / 初始化与写回 Q** 时，**无条件申请并使用 `n²` 大小的
UB 缓冲 `tA`、`tQ`**；而 `n>128` 的占位分支也依赖这些缓冲做 Jacobi 迭代。
真机 UB 约 **192KB** ⇒ `n=256` 时 `tA + tQ = 2 × 256² × 4B = 512KB`，**根本放不下**。
（⚠️ 本地 CPU 仿真的 UB 是**模拟的、不设硬限** ⇒ 本地能跑 n=256 却 `λ_relmax=1.000`。
 这就是「本地全绿 ≠ 平台通过」的具体来源。）

⇒ **正解不是把 `needGmWs` 上界改大**，而是**让 A/Q 不再常驻 UB**。三条路线（挑一条，写明取舍）：

| 路线 | 做法 | UB 压力 | 单轮可完成性 |
|---|---|---|---|
| **a) 分块 tile** | 按行块/列块处理，UB 只放 `kB × n` 条带，`tA`/`tQ` 复用同一块 | 中 | 较可能（可分批） |
| **b) GM 直算** | A/Q 全程驻 GM，UB 只做小窗 | 最小 | 难（改动面大） |
| **c) 最小第一步** | 只把 host 的 workspace 定量改成按 `(n,batch)` 计算 **+ 上界保护 + 早退日志**，让 n>128 形状至少能申请到 workspace，为后续分块铺路 | — | **最容易落地** |

⚠️ 若你判断 a/b 都超出单轮可安全完成的范围 ⇒ **本轮就落地路线 c**（它是真实、可验证、
可回滚的推进，不是敷衍），并把「下一步 = 实现哪个分块」写清楚。**不要以「无法安全落地」收尾。**

kernel `iFloats=(n<=128)?(6*(n+8)):8` + `else if (n <= 128)`、host `needGmWs=(n>50 && n<=128)`
⇒ 现状 n>128 走**占位路径、dstedc 分治段没跑**。**本机实测**（2026-10-15）：
```
n=128  pr_V=1.000000 mism=0/16384      λ_relmax=3.3e-07   PASS
n=200  pr_V=0.054225 mism=37831/40000  λ_relmax=1.000     FAIL（特征值差 100%）
n=256  pr_V=0.062851 mism=61417/65536  λ_relmax=1.000     FAIL
```
本地验收命令（⚠️ 必须用独立 OUT，勿踩 daemon 的 state/simbuild）：
```bash
cd /home/wzh/go/cannjudge/eigh
rm -rf /tmp/v && OUT=/tmp/v bash work/dstedc/sim/run.sh <n> <batch> 0 101 /tmp/v/out.txt
PYTHONPATH=/home/wzh/go/pylibs python3 work/dstedc/sim/check_sim.py /tmp/v/out.txt
```
判据：`pr_V >= 0.99` 且 `λ_relmax < 1e-3`（`λ_relmax=1.0` 表示特征值完全没算对）。
**三条隔离要求**（否则打坏现有 8 个点）：改 workspace 定量 / 改 iFloats 与分段 / 改分支，
且**提交前必须本地回归 n=16/25/50/64/128 全绿**。

## 本轮方向（planner 已定）
- 方向: {plan.get('direction')}
- 目标文件: {plan.get('file')}
- 预期: {plan.get('expected')}
- 验收标准: {plan.get('acceptance')}
- 风险: {plan.get('risk')}

## {review_head}
{review_constraints}
{review_note}

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
{chr(10).join(f'- {k}: {v.get("verdict","")} {((v.get("text") or "")[:280])}' for k,v in (critiques or {}).items())}

## 红线说明（消除歧义）
- **允许**：写本迭代自己的目录（`work/nightly/rounds/round-N-pre/` 快照、`briefs/`、`logs/`、`state/`）。
- **禁止**：改 `versions/`、`docs/`、`CHANGELOG.md`（工程资产），以及**为了让本地跑绿而修改测试脚本/资产**。

## 你要做的事（严格按序，每步先验证再下一步）
1. 先读 `{EIGH}/submit/code/op_kernel/linalg_eigh.cpp` 和 `submit/code/op_host/linalg_eigh.cpp`，
   理解当前分段逻辑（n≤25 dsteqr / 25<n≤50 dstedc-UB / 50<n≤128 dstedc-GM /
   **n>128 目前是占位路径，本轮可能要把它实现出来**）。
2. 按上面的方向改代码。**只做这一个方向**，不要顺带重构。
3. 改完先跑本地语法验收: `bash {EIGH}/submit/check_build.sh`（必须 exit 0）。
4. 再跑本地仿真验证: `/home/wzh/go/cannjudge/pyvenv/bin/python {HERE}/verify.py gate`
   （必须全绿）。若涉及大 n，额外跑一次对应形状（见 verify.py sim 用法）。
5. 若本地验收不过，回退你的改动（`git checkout` 或手动还原）并报告失败原因。

## 红线
- **不要**修改 `submit/code` 以外的任何文件（不要动 versions/ docs/ CHANGELOG.md）。
- **不要**提交到平台（提交由主控脚本做）。
- 每次改动前先备份到 `work/nightly/rounds/round-{round_no}-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。"""
    os.makedirs(BRIEFS, exist_ok=True)
    bpath = f"{BRIEFS}/round-{round_no}.md"
    with open(bpath, "w", encoding="utf-8") as f:
        f.write(brief)
    sid = dsh_client.create_with_model(EIGH, preset="ruflo", model=EXECUTOR)
    # ★ 文件投递（正文直发会被 content_filter 拦）
    dsh_client.prompt(sid, f"请读取文件 {bpath} 并严格按其中的任务书执行。开始前先读该文件全文。")
    ok, waited = dsh_client.wait_settle(sid, timeout=3600, interval=20, idle_grace=60)
    h = dsh_client.history(sid, limit=120, max_chars=1500)
    # 提取最后的 assistant 文本作为报告
    report = ""
    for ev in h.get("events", []):
        e = ev.get("event", {})
        if e.get("type") == "assistant/message":
            for blk in (e.get("data", {}).get("message", {}).get("content") or []):
                if blk.get("type") == "text":
                    report = blk.get("text") or report
    return {"sid": sid, "settled": ok, "waited_s": waited, "report": report[:4000]}


# ---------------- P5/P6 ----------------
def p5_verify():
    return verify.gate()


def p6_submit(dry=False):
    return submit.full(dry=dry, maxwait=900)


def check_stop(st):
    if st.get("stop"):
        return "manual-stop"
    if st["best_avg"] >= TARGET_AVG - 1e-9:
        return "target-reached"
    if st["round"] >= MAX_ROUNDS:
        return "max-rounds"
    if st["submits"] >= MAX_SUBMITS:
        return "max-submits"
    if st["stall"] >= STALL_LIMIT:
        return "stalled"
    return None


def run_round(dry_submit=False):
    st = load_loop()
    st["round"] += 1
    rn = st["round"]
    log(f"=== ROUND {rn} START (submits={st['submits']} best_avg={st['best_avg']:.4f}) ===")
    rec = {"round": rn, "ts": datetime.now().isoformat(timespec="seconds"), "dry": dry_submit}
    try:
        # ★ P0：读现状 —— **真正的平台 PR 同步**（docstring 一直承诺，但从未实现：
        #   旧版只在 P6 提交后回写，导致从未提交的轮次里 best_avg 永远停在 0.0，
        #   而 planner 看到的是"0 分"，与平台真值 0.6566 严重脱节）。
        #   只读操作；Chrome/登录态不可用时优雅降级（不阻塞本轮）。
        try:
            t0 = submit.platform_pr()
            if t0.get("ok"):
                st["best_avg"] = t0["avg"]
                st["best_pr"] = t0["prs"]
                st["plat_sid"] = t0["sid"]
                rec["p0_platform_truth"] = {"sid": t0["sid"], "avg": t0["avg"],
                                            "plat_status": t0.get("plat_status")}
                log(f"P0 平台真值同步: sid={t0['sid']} avg={t0['avg']:.4f} "
                    f"prs={[round(x,4) for x in t0['prs']]}")
            else:
                log(f"P0 平台真值不可用（{str(t0.get('err'))[:80]}）⇒ 沿用 loop.json")
        except Exception as _e:
            log(f"P0 平台真值异常（{type(_e).__name__}: {str(_e)[:80]}）⇒ 沿用 loop.json")

        # ★ P0-1：真实装配上下文（旧版只有 kernel + 死代码 ctx['doc']）
        prior = {}
        try:
            prev = json.load(open(f"{ROUNDS}/round-{rn-1}.json", encoding="utf-8"))
            prior = prev
        except Exception:
            pass
        ctx = {"kernel": read_kernel_snapshot(),
               "brief": read_brief(),
               "changelog": read_recent_changelog(),
               "ledger": ledger_block(),
               "prior_report": ((prior.get("exec") or {}).get("report") or "")[:3500]}
        rec["ctx_ok"] = True
        rec["ctx_sizes"] = {k: len(v or "") for k, v in ctx.items()}

        # P1/P2/P3：带批评反馈 + 指纹去重的 replan 内循环（最多 PLAN_ATTEMPTS 次）
        plan = None
        crit = None
        adj = None
        seen_fp = seen_fingerprints()
        seen_fam = denied_families()          # ★ 族级（跨措辞稳定，主力去重）
        blocked_by = None
        for attempt in range(1, PLAN_ATTEMPTS + 1):
            log(f"P1 planner (attempt {attempt})...")
            plan = p1_plan(st, ctx, prior_critiques=(crit if attempt > 1 else None), attempt=attempt)
            if not plan.get("ok"):
                log(f"P1 FAIL: {plan.get('err')}")
                blocked_by = "planner-fail"
                continue
            # ★ P0-2 硬去重门：方向指纹撞上历史 ⇒ 打回重规划（消灭"同一方向连试 8 轮"）
            fp = dir_fingerprint(plan.get("direction"))
            fam = norm_family(plan.get("family"))
            rec["fp"] = fp
            rec["family"] = plan.get("family")
            # 族级优先（实测文本指纹跨措辞零碰撞 ⇒ 单靠它拦不住"连试 8 轮"）
            if fam and fam in seen_fam:
                hit = ",".join(sorted(seen_fam[fam], key=lambda x: (int(re.sub(r"\D", "", x) or 0), x)))
                log(f"P1 方向族 '{plan.get('family')}' 已否证/已执行（{hit}）⇒ 打回重规划")
                blocked_by = "family-denied"
                crit = {"_dedupe": {"ok": False, "verdict": "REJECT",
                                    "text": f"本轮方向族 `{plan.get('family')}` 已被执行并失败"
                                            f"（轮次 {hit}）或已被明确否证，禁止重复。"
                                            "必须换一个**不同族**的方向。",
                                    "err": "family-denied"}}
                continue
            if fp in seen_fp:
                log(f"P1 fingerprint {fp} 与历史方向重合 ⇒ 打回重规划")
                blocked_by = "fingerprint-dup"
                crit = {"_dedupe": {"ok": False, "verdict": "REJECT",
                                    "text": f"本轮方向指纹 {fp} 与台账中已尝试/已否证方向逐字重合，"
                                            "禁止重复。必须换一个**不同族**的方向。",
                                    "err": "fingerprint-dup"}}
                continue
            log(f"P2 critics ({len(CRITICS)} models, parallel) attempt {attempt}...")
            crit = p2_critique(st, plan, ctx)
            adj = p3_adjudicate(st, plan, crit)
            log(f"P3 {adj['reason']} pass={adj['passed']} (attempt {attempt})")
            if adj["passed"]:
                blocked_by = None
                break
            log(f"P3 REJECTED at attempt {attempt} — replan with critique feedback")
            blocked_by = "review-reject"
            # P0-4 配套：把 REJECT 的理由作为硬反馈注入下一轮 planner
            crit["_review"] = {"ok": False, "verdict": "REJECT",
                               "text": "Gemini 审核 REJECT：" + (adj.get("block_reason") or adj.get("reason") or ""),
                               "err": "review-reject"}
        rec["plan"] = plan
        rec["critiques"] = crit
        rec["adjudication"] = adj
        rec["blocked_by"] = blocked_by
        if not plan or not plan.get("ok"):
            rec["verdict"] = "planner-fail"
            _finish_round(st, rec)
            return rec
        if not adj or not adj["passed"]:
            log(f"本轮未进入 P4（blocked_by={rec.get('blocked_by')}）— count as stall")
            rec["verdict"] = "rejected"
            st["stall"] += 1
            _finish_round(st, rec)
            return rec

        # P4
        log("P4 execute (dsh ruflo + luna)...")
        bdir = snapshot(rn)
        rec["snapshot"] = bdir
        # 清理旧快照文件名的副本（只保留 3 件套）
        ex = p4_execute(st, plan, ctx, rn, critiques=crit, review=adj)
        rec["exec"] = ex
        log(f"P4 done settled={ex['settled']} waited={ex['waited_s']}s")

        # P5
        log("P5 verify gate...")
        vg = p5_verify()
        rec["verify"] = {"ok": vg.get("ok"), "sims": [(s.get("n"), s.get("ok")) for s in vg.get("sims", [])],
                         "syntax_ok": vg.get("syntax", {}).get("ok")}
        log(f"P5 gate ok={vg.get('ok')}")
        if not vg.get("ok"):
            log("P5 FAIL — auto rollback to snapshot")
            rollback(bdir)
            rec["rolled_back"] = True
            rec["verdict"] = "verify-fail"
            _finish_round(st, rec)
            return rec

        # P6
        # 提交前检查：kernel 是否真有改动（无改动 = 执行体没产出，跳过提交省次数）
        import hashlib
        def _md5(p):
            try:
                with open(p, "rb") as f:
                    return hashlib.md5(f.read()).hexdigest()
            except Exception:
                return None
        cur_k = _md5(f"{EIGH}/submit/code/op_kernel/linalg_eigh.cpp")
        snap_k = _md5(f"{bdir}/linalg_eigh_kernel.cpp")
        cur_h = _md5(f"{EIGH}/submit/code/op_host/linalg_eigh.cpp")
        snap_h = _md5(f"{bdir}/linalg_eigh_host.cpp")
        changed = (cur_k != snap_k) or (cur_h != snap_h)
        rec["changed"] = changed
        if not changed:
            log("P6 SKIP — kernel 无改动（执行体未产出有效修改）")
            rollback(bdir)
            rec["verdict"] = "no-change"
            st["stall"] += 1          # ★ P1-3：no-change 计入 stall（原不计 ⇒ 可无限空转）
            _finish_round(st, rec)
            return rec

        log(f"P6 submit (dry={dry_submit})...")
        submits_before = st["submits"]
        sb = p6_submit(dry=dry_submit)
        # ★ P0-3：落盘**完整** submit 记录（旧版只留 6 个字段、丢掉 submit_out ⇒ 失败不可诊断）
        rec["submit"] = {k: sb.get(k) for k in
                         ("ok", "stage", "sid", "pre_sid", "post_sid", "prs", "avg",
                          "status", "err", "submit_rc")}
        rec["submit"]["submits_before"] = submits_before
        rec["submit"]["submit_out"] = (sb.get("submit_out") or "")[-6000:]
        rec["submit"]["poll_out"] = (sb.get("poll_out") or "")[-3000:]
        if not dry_submit:
            st["submits"] += 1
        log(f"P6 stage={sb.get('stage')} sid={sb.get('sid')} avg={sb.get('avg')} "
            f"prs={sb.get('prs')} err={sb.get('err')}")

        if dry_submit:
            # ★ dry 模式不发真实提交 ⇒ ①不做平台真值查询 ②**必须回滚执行体改动**
            #   （dry 不提交，改动既无意义又违反任务书纪律第 6 条"不留半成品"）
            #   ③不计 stall、不改 best_*（dry 不产生平台反馈）
            rollback(bdir)
            rec["rolled_back_dry"] = True
            rec["verdict"] = "dry-ok"
            _finish_round(st, rec)
            return rec

        # ★ 安全网 A：记住提交**前**的均分（本轮变差要以它为基准回滚）
        before_avg = st.get("best_avg") or 0.0

        # ★ P0-3：增益判定 —— 优先信平台真值（独立于本次提交的解析路径）
        truth = submit.platform_pr()
        if truth.get("ok"):
            log(f"P6 platform truth: sid={truth['sid']} avg={truth['avg']:.4f}")
        else:
            log(f"P6 platform truth 不可用（{str(truth.get('err'))[:80]}）⇒ 退回本次解析")
        _apply_gain(st, rec, sb, truth)
        rec["avg_before"] = before_avg

        # ★ 安全网 A：变差 ⇒ 回滚 best 并重提交（无人值守的保命线）
        try:
            if revert_if_regressed(st, rec, sb, truth, before_avg):
                # 回滚后状态以"恢复结果"为准
                t2 = rec.get("guard_recheck") or {}
                if t2.get("avg") is not None:
                    st["best_avg"] = t2["avg"]
                    st["best_pr"] = t2.get("prs") or st.get("best_pr")
                rec["verdict"] = "regressed-reverted"
        except Exception as e:
            log(f"安全网A 异常（不阻塞下一轮）: {type(e).__name__}: {e}")

        # ★ 分数档案：归档本轮平台成绩 + 内核副本（保留**多份**高分基线）
        try:
            archive_score(st, rec, truth)
        except Exception as e:
            log(f"分数档案归档异常（不阻塞）: {type(e).__name__}: {e}")

        # ★ 安全网 A 配套：**只有严格更好**才刷新 best 快照。
        #   否则"同分"或"平台抖动回读旧值"会把旧的高分版本覆盖掉（用户明确担心意外掉分）。
        try:
            if truth and truth.get("ok") and rec.get("verdict") == "improved":
                if truth["avg"] > (before_avg or 0.0) + 1e-9:
                    snapshot_best(force=True)
                else:
                    log("同分/未严格更好 ⇒ 保留原 best 快照，不覆盖")
        except Exception as e:
            log(f"best 快照刷新异常: {e!r}")
        _finish_round(st, rec)
        return rec
    except Exception as e:
        rec["verdict"] = "exception"
        rec["err"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc()[-2000:]
        log(f"ROUND EXCEPTION: {rec['err']}")
        _finish_round(st, rec)
        return rec


def _apply_gain(st, rec, sb, truth):
    """★ P0-3 增益判定（抽为纯函数以便单测）。

    规则：优先信**平台真值**（`truth`）；无真值才退回本次提交的解析结果（`sb`）。
    - 取到新均分且 > 历史 best ⇒ improved，stall 归零
    - 取到新均分但未超历史 best ⇒ no-gain，stall+1
    - 完全取不到均分 ⇒ submit-unresolved，stall+1
      （旧版此处叫 submit-fail 并直接吞掉，导致"提交成功却累计 stall"的假失败不可见）
    """
    prev_avg = st.get("best_avg") or 0.0
    if truth and truth.get("ok"):
        st["best_avg"] = truth["avg"]
        st["best_pr"] = truth["prs"]
        rec["platform_truth"] = {"sid": truth["sid"], "avg": truth["avg"],
                                 "prs": truth["prs"], "plat_status": truth.get("plat_status")}
    new_avg = (truth.get("avg") if (truth and truth.get("ok")) else sb.get("avg"))
    if new_avg is None:
        st["stall"] += 1
        rec["verdict"] = "submit-unresolved"
    elif new_avg > prev_avg + 1e-6:
        st["stall"] = 0
        rec["verdict"] = "improved"
    else:
        st["stall"] += 1
        rec["verdict"] = "no-gain"
    return rec["verdict"]


def _finish_round(st, rec):
    os.makedirs(ROUNDS, exist_ok=True)
    with open(f"{ROUNDS}/round-{rec['round']}.json", "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    # ★ P0-2：把本轮写进"跟随循环不断更新"的台账（所有 early-return 路径也经过这里）
    try:
        rec["fp"] = append_ledger(rec["round"], rec.get("plan"), rec, rec.get("verdict"))
    except Exception as e:
        log(f"ledger append fail: {e}")
    st.setdefault("history", []).append({"round": rec["round"], "verdict": rec.get("verdict"),
                                         "avg": (rec.get("submit") or {}).get("avg")})
    st["status"] = rec.get("verdict")
    save_loop(st)
    log(f"ROUND {rec['round']} END verdict={rec.get('verdict')}")


def daemon():
    log("daemon start")
    # ★ 生效配置必须落日志：无人值守时"实际生效的 MAX_ROUNDS/STALL_LIMIT 是多少"
    #   只能靠日志确认（env 经多层转发 —— reasonix → bwrap → bash → setsid → python ——
    #   任何一层丢失都会静默变成默认值）。实测踩过：怀疑 MAX_ROUNDS 被默认成 20，
    #   但无法从外部读 /proc/<pid>/environ（沙箱 Permission denied）⇒ 必须自报。
    log(f"生效配置 MAX_ROUNDS={MAX_ROUNDS} MAX_SUBMITS={MAX_SUBMITS} "
        f"STALL_LIMIT={STALL_LIMIT} DECLINE_MARGIN={DECLINE_MARGIN} "
        f"PLAN_ATTEMPTS={PLAN_ATTEMPTS} DRY={os.environ.get('NIGHTLY_DRY', '0')} "
        f"TARGET_AVG={TARGET_AVG}")
    # ★ 启动即建立 best 快照（无人值守的保命线：变差时回滚到它）
    try:
        if snapshot_best():
            log("（首次启动：以当前 submit/code 作为 best 基线）")
    except Exception as e:
        log(f"best 快照建立失败: {e!r}（安全网A 将不可用）")
    while True:
        try:
            st = load_loop()
            stop = check_stop(st)
            if stop:
                log(f"STOP: {stop}")
                st["status"] = f"stopped:{stop}"
                save_loop(st)
                return                      # 正常终止（try 内 return 安全，不会被吞）
            run_round(dry_submit=os.environ.get("NIGHTLY_DRY", "0") == "1")
            time.sleep(5)
        except Exception as e:
            # ★ 无人值守：单轮之外的意外异常（磁盘/IO/编码/环境）不得让整夜停摆
            log(f"daemon 层异常（不退出，30s 后继续）：{type(e).__name__}: {e}")
            log(traceback.format_exc()[-1500:])
            time.sleep(30)


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else "status"
    if c == "once":
        print(json.dumps(run_round(dry_submit=(os.environ.get("NIGHTLY_DRY", "0") == "1")),
                         ensure_ascii=False, indent=1)[:3000])
    elif c == "daemon":
        daemon()
    elif c == "snapshot":
        print("snapshot_best ->", snapshot_best(force="--force" in sys.argv))
    elif c == "restore":
        print("restore_best ->", restore_best())
    elif c == "scores":
        ms = list_scores()
        if not ms:
            print("（分数档案为空）")
        for i, m in enumerate(ms):
            print("%2d) %-34s avg=%.4f  prs=%s  sid=%s  %s" % (
                i, m.get("tag"), m.get("avg") or 0, m.get("prs"),
                (m.get("sid") or "")[:8], m.get("plat_status") or ""))
    elif c == "restore-score":
        tag = sys.argv[2] if len(sys.argv) > 2 else None
        print("restore_score ->", restore_score(tag))
    elif c == "status":
        print(json.dumps(load_loop(), ensure_ascii=False, indent=1))
    elif c == "stop":
        st = load_loop()
        st["stop"] = True
        save_loop(st)
        print("stop flag set")
    else:
        print("usage: orchestrator.py once|daemon|status|stop|snapshot|restore|scores|restore-score [tag]")
