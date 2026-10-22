#!/usr/bin/env python3
"""verify.py — 本地机器验收（夜间迭代的信任根）

三层验收（退出码 0 = 通过）:
  1. syntax()  — submit/check_build.sh：kernel + host 语法编译
  2. sim(n,...)— CPU 仿真跑指定形状 + check_sim.py 判 pr
  3. gate()    — 组合：语法过 + 关键形状(sim) 全绿

★ 验收标准对夜间迭代的意义：dsh 执行体产出改动后，先过这里，再提交平台。
  - syntax 必须过（否则平台编译错，浪费提交次数）
  - sim 的 n=16/15/50（UB 路径）必须逐位 1.0（回归保护）
  - sim 的 n=64（GM 路径）不应回归（当前平台 pr≈0.93~0.95）

用法:
  python verify.py syntax
  python verify.py sim <n> <batch> <uplo> <seed>
  python verify.py gate            # 回归保护组合
"""
import json, os, re, subprocess, sys, time

EIGH = "/home/wzh/go/cannjudge/eigh"
PY = "/home/wzh/go/cannjudge/pyvenv/bin/python"
SIM = f"{EIGH}/work/dstedc/sim/run.sh"
CHECK = f"{EIGH}/work/dstedc/sim/check_sim.py"
OUTBASE = f"{EIGH}/work/nightly/state/simbuild"


def sh(cmd, timeout=1800):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=EIGH)
    return p.returncode, p.stdout, p.stderr


def syntax():
    rc, o, e = sh(f"bash {EIGH}/submit/check_build.sh", timeout=900)
    return {"ok": rc == 0, "rc": rc, "out": (o or "")[-1500:], "err": (e or "")[-1500:]}


def sim(n, batch=1, uplo=0, seed=101, skip_build=True):
    out = f"{OUTBASE}/y{n}b{batch}s{seed}.txt"
    # 首次（无 app）必须完整构建；否则复用同一 OUT 的 app
    have_app = os.path.exists(f"{OUTBASE}/app")
    sb = "1" if (skip_build and have_app) else "0"
    env = f"OUT={OUTBASE} SKIP_BUILD={sb}"
    rc, o, e = sh(f"{env} bash {SIM} {n} {batch} {uplo} {seed} {out}", timeout=1800)
    if rc != 0:
        return {"ok": False, "stage": "run", "rc": rc, "err": (e or "")[-1500:], "out": (o or "")[-800:]}
    rc2, o2, e2 = sh(f"{PY} {CHECK} {out}", timeout=600)
    txt = (o2 or "") + (e2 or "")
    # 解析逐 batch pr / FAIL
    fail = 0
    for m in re.finditer(r'FAIL', txt):
        fail += 1
    prs = [float(x) for x in re.findall(r'pr_V=([0-9.]+)', txt)]
    return {"ok": rc2 == 0 and "FAIL" not in txt, "rc": rc2, "n": n, "batch": batch,
            "fail_lines": fail, "pr_min": min(prs) if prs else None,
            "out": txt[-1800:]}


def gate():
    """回归保护：syntax + 关键形状必须全绿。

    ★ 2026-10-15 夜扩面（用户目标 12/12 全 PASS）：
      原 gate 只有 n=16/15/50（UB 路径）——而目标是
        · n=128（pr 0.9336/0.9453 → 1.0）
        · n=256/200（当前 0 分，需真正实现 n>128 分治路径）
      只验 UB 路径等于"gate 全绿但目标形状从未被验证过"（P6 gate ok=True 却不代表有改进）。
      故加入 n=64 / n=128 回归保护。
    ⚠️ 开销：本地首建仿真器 ~1min，之后每形状数十秒；daemon 每轮只跑一次，可接受。
    ⚠️ 兼容：`NIGHTLY_GATE_SHAPES` 可用 `n:b,n:b` 覆盖（调试用）。
    """
    res = {"syntax": syntax()}
    if not res["syntax"]["ok"]:
        res["ok"] = False
        return res
    env = os.environ.get("NIGHTLY_GATE_SHAPES", "").strip()
    if env:
        shapes = []
        for part in env.split(","):
            n, _, b = part.strip().partition(":")
            shapes.append((int(n), int(b or 1)))
    else:
        shapes = [(16, 1), (15, 1), (50, 3), (64, 1), (128, 1)]
    sims = []
    for n, b in shapes:
        s = sim(n, b, 0, 101)
        sims.append(s)
    res["sims"] = sims
    res["ok"] = all(s["ok"] for s in sims)
    return res


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else "gate"
    if c == "syntax":
        print(json.dumps(syntax(), ensure_ascii=False, indent=1)[:2000])
    elif c == "sim":
        args = [int(x) for x in sys.argv[2:6]]
        print(json.dumps(sim(*args), ensure_ascii=False, indent=1)[:2500])
    elif c == "gate":
        print(json.dumps(gate(), ensure_ascii=False, indent=1)[:3000])
    else:
        print("usage: verify.py syntax|sim <n> <batch> <uplo> <seed>|gate")
