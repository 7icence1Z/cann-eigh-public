#!/usr/bin/env python3
"""submit.py — CANNJudge 提交与读果封装（夜间迭代的真实提交环节）

流程（复现自 dynamic-task-brief-current.md「提交链路」）:
  1. sync()   — cp submit/code/* → cannjudge-bot/src/*
  2. payload()— 生成 _payload.json（3 个文件内容；tiling_key 不入 payload）
  3. submit() — kill chrome → node submit2.js  → 解析 submission id
  4. poll(sid)— node poll_sub.js <sid> 900 → 逐位 pr

用法:
  python submit.py sync                # 只同步
  python submit.py payload             # 只生成 payload
  python submit.py dry                 # 同步 + payload + dry 提交
  python submit.py submit              # 真实提交（返回 sid）
  python submit.py poll <sid>          # 读果
  python submit.py full                # sync+payload+submit+poll（夜间主入口）

★ 所有 node 命令必须经 Windows cmd（WSL 无法直跑 Windows node+chrome）。
★ 提交上限 50 次/天（平台），夜间按需调用。
"""
import json, os, re, subprocess, sys, time

WSL = "/mnt/c/Users/汪子恒"
BOT = f"{WSL}/cannjudge-bot"
EIGH = "/home/wzh/go/cannjudge/eigh"
WIN_BOT = r"C:\Users\汪子恒\cannjudge-bot"
CMD = "/mnt/c/Windows/System32/cmd.exe"
TASKKILL = "/mnt/c/Windows/System32/taskkill.exe"

FILES = [
    ("op_kernel/linalg_eigh.cpp", "submit/code/op_kernel/linalg_eigh.cpp"),
    ("op_host/linalg_eigh.cpp", "submit/code/op_host/linalg_eigh.cpp"),
    ("op_kernel/linalg_eigh_tiling.h", "submit/code/op_kernel/linalg_eigh_tiling.h"),
]


def sh(cmd, timeout=600, cwd=None):
    # 2026-10-15: Windows 侧输出是 GBK（0xb4 等），text=True 默认 locale 解码会崩。
    p = subprocess.run(cmd, shell=True, capture_output=True, timeout=timeout, cwd=cwd)
    def _dec(b):
        for enc in ("utf-8", "gbk"):
            try: return b.decode(enc)
            except (UnicodeDecodeError, ValueError): continue
        return b.decode("utf-8", errors="replace")
    return p.returncode, _dec(p.stdout), _dec(p.stderr)


def sync():
    for dst, src in FILES:
        rc, o, e = sh(f"cp {EIGH}/{src} {BOT}/src/{dst}")
        if rc != 0:
            return False, f"cp 失败 {src}: {e}"
    return True, "synced 3 files"


def payload():
    data = {}
    for dst, src in FILES:
        with open(f"{BOT}/src/{dst}", encoding="utf-8") as f:
            data[dst] = f.read()
    with open(f"{BOT}/_payload.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    return True, f"payload {sum(len(v) for v in data.values())} chars"


def kill_chrome():
    sh(f"{TASKKILL} /IM chrome.exe /F", timeout=30)
    time.sleep(3)


def run_node(script, extra="", timeout=900, dry=False):
    arg = " --dry" if dry else ""
    full = f'cd /d {WIN_BOT} && node {script}{extra}{arg}'
    rc, o, e = sh(f'{CMD} /c "{full}"', timeout=timeout)
    return rc, o, e


def do_submit(dry=False):
    kill_chrome()
    rc, o, e = run_node("submit2.js", dry=dry, timeout=900)
    out = (o or "") + (e or "")
    return rc, out


def poll(sid, maxwait=900):
    rc, o, e = run_node("poll_sub.js", extra=f" {sid} {maxwait}", timeout=maxwait + 120)
    return rc, (o or "") + (e or "")


def parse_pr(out):
    """解析 poll 输出中的逐位 pr。返回 (prs, score, status)。"""
    prs = []
    for m in re.finditer(r'\[\s*\d+\]\s+tc=\S+\s+st=\S+\s+pr=([0-9.]+)', out):
        prs.append(float(m.group(1)))
    score = None
    ms = re.search(r'score\s+([0-9.]+)', out)
    if ms:
        score = float(ms.group(1))
    st = None
    mst = re.search(r'status=(\S+)', out)
    if mst:
        st = mst.group(1)
    return prs, score, st


def domain_gate():
    """提交前门禁：拦截 AscendC 域错误（本地 check_build.sh 查不出）。
    2026-10-15 加入：lambda 域 / 头文件域 两类错误已各烧掉 2 次平台提交。"""
    sc = "/home/wzh/go/cannjudge/eigh/work/nightly/tools/check_domain.sh"
    if not os.path.exists(sc):
        return True, "gate script absent (skip)"
    p = subprocess.run(["bash", sc], capture_output=True, timeout=60)
    out = p.stdout.decode("utf-8", errors="replace")
    if p.returncode != 0:
        return False, "DOMAIN GATE FAILED\n" + out[-1200:]

    # ★ 编译门禁（2026-10-15 事故：某轮留下 "cannot bind non-const lvalue reference ... to an rvalue"
    #   这类编译错误，若被提交会白烧配额）
    cb = "/home/wzh/go/cannjudge/eigh/submit/check_build.sh"
    if os.path.exists(cb):
        q = subprocess.run(["bash", cb], capture_output=True, timeout=600)
        qo = (q.stdout + q.stderr).decode("utf-8", errors="replace")
        if q.returncode != 0 or "error:" in qo:
            errs = [l for l in qo.split("\n") if "error:" in l][:5]
            return False, "BUILD GATE FAILED (rc=%d)\n%s" % (q.returncode, "\n".join(errs) or qo[-900:])
    return True, out.strip().split("\n")[-1]


def latest_submission(n=1):
    """★ 权威 sid 来源（2026-10-15 P0-3 修复）。

    为什么需要它：`submit2.js` 的 stdout **从不打印 submission id**（只打印
    注入校验 + `页面反馈: <body 末 600 字符>`），所以旧版 `parse_sid(out)` 只能
    去页面反馈的正文里碰运气抓 24 位 hex —— 这是 R12/R18/R19 三次"提交成功却
    被记为 submit-fail"的唯一根因。真实 sid 只能从平台提交列表接口拿。

    输出行格式（query_list.js）: "ID <24hex> | <时间> | <状态>"
    返回 list[{"sid","ts","status"}]，失败返回 []。
    """
    rc, o, e = run_node("query_list.js", extra=f" {max(1, int(n))}", timeout=300)
    out = (o or "") + (e or "")
    rows = []
    for m in re.finditer(r'^ID\s+([0-9a-f]{24})\s*\|([^|]*)\|(.*)$', out, re.M):
        rows.append({"sid": m.group(1), "ts": m.group(2).strip(), "status": m.group(3).strip()})
    return rows


def platform_pr():
    """★ 平台真值：最新一条提交的逐位 pr + 均分（用于回写 best_avg/best_pr）。

    比 poll_sub.js 的解析更稳（query_detail.js 直接吐 `--- case <tc> | status S |
    time T | pr P | score X` 逐行）。返回 dict，失败时 ok=False。
    """
    rows = latest_submission(1)
    if not rows:
        return {"ok": False, "err": "query_list 无输出（或未登录）"}
    sid = rows[0]["sid"]
    rc, o, e = run_node("query_detail.js", extra=f" {sid}", timeout=300)
    out = (o or "") + (e or "")
    prs = [float(m.group(1)) for m in re.finditer(r'\|\s*pr\s+([0-9.]+)', out)]
    mst = re.search(r'STATUS:\s*(\S+)', out)
    return {"ok": bool(prs), "sid": sid, "ts": rows[0]["ts"], "plat_status": rows[0]["status"],
            "prs": prs, "status": (mst.group(1) if mst else None),
            "avg": (sum(prs) / len(prs)) if prs else None, "out": out[-2500:]}


def full(dry=False, maxwait=900):
    """全链：sync → 域/编译门禁 → payload → 提交 → 权威 sid → poll → 逐位 pr。

    ★ 返回值恒为 dict。旧版在 sync/门禁失败时返回 `(False, msg)` 元组，
      而 orchestrator 用 `sb.get("ok")` 读它 ⇒ AttributeError ⇒ 整轮记 exception。
    ★ sid 判定：提交前后各取一次平台列表；仅当 sid 发生变化才认为"新提交已产生"，
      避免注入失败/超时后把**上一条旧提交的成绩**误当本轮成绩。
    """
    ok, msg = sync()
    if not ok:
        return {"ok": False, "stage": "sync", "err": msg}
    # ★ 域门禁（本地语法检查查不出的 AscendC 域错误）
    gok, gmsg = domain_gate()
    if not gok:
        return {"ok": False, "stage": "domain-gate", "err": gmsg}

    if dry:
        rc, out = do_submit(dry=True)
        return {"ok": True, "stage": "dry", "submit_rc": rc,
                "submit_out": (out or "")[-4000:], "dry": True}

    ok, msg = payload()
    if not ok:
        return {"ok": False, "stage": "payload", "err": msg}

    pre = latest_submission(1)
    pre_sid = pre[0]["sid"] if pre else None

    rc, out = do_submit(dry=False)
    res = {"ok": False, "stage": "submit", "submit_rc": rc,
           "submit_out": (out or "")[-6000:], "pre_sid": pre_sid}
    if "❌ 注入校验失败" in (out or "") or (out or "").strip().startswith("FAIL"):
        res["err"] = "注入校验失败/异常 ⇒ 未产生提交"
        return res

    post = latest_submission(2)
    sid = post[0]["sid"] if post else None
    res["post_sid"] = sid
    if not sid or sid == pre_sid:
        res["stage"] = "no-new-submission"
        res["err"] = f"平台列表未见新提交（pre={pre_sid} post={sid}）"
        return res
    res["sid"] = sid

    rc2, o2 = poll(sid, maxwait=maxwait)
    prs, score, st = parse_pr(o2)
    res.update({"stage": "poll", "poll_out": (o2 or "")[-4000:], "prs": prs,
                "score": score, "status": st,
                "avg": (sum(prs) / len(prs)) if prs else None})
    res["ok"] = bool(prs)
    if not prs:
        res["err"] = "poll 未解析到逐位 pr（判分中或读取失败）"
    return res


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "dry"
    if cmd == "sync":
        print(sync())
    elif cmd == "payload":
        print(payload())
    elif cmd == "dry":
        print(json.dumps(full(dry=True), ensure_ascii=False, indent=1)[:2500])
    elif cmd == "submit":
        print(json.dumps(full(dry=False, maxwait=900), ensure_ascii=False, indent=1)[:3000])
    elif cmd == "poll":
        print(poll(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 900)[1][-2500:])
    else:
        print("usage: submit.py sync|payload|dry|submit|poll <sid>")
