"""fetch_board.py -- 抓取官方 eigh 榜单一手数据（无需登录）。

用法:
    py -3 D:\\cann2026\\ref\\tools\\board\\fetch_board.py
    py -3 fetch_board.py --problem eigh_v2      # 默认
    py -3 fetch_board.py --raw out.json         # 只存 JSON
    py -3 fetch_board.py --quiet                # 只存 JSON，不打印

为什么用它:
    `cannjudge.cn/api/submissions/{id}` 需要登录(403)，但 `cann-elec.gccorg.com/api/ranking.php`
    是公开的，且返回字段更多: team / submitter / 每格 time / testcases[].tbest。

注意:
    PHP 端有约 1 分钟缓存，偶发 60s 无响应 —— 脚本自带重试。
"""
import argparse
import io
import json
import math
import os
import sys
import time
import urllib.request

# ---- 题目 id（eigh 的两个榜）-------------------------------------------------
PROBLEMS = {
    # 名字: problemId
    "eigh_v2": "6ae1a7d01dac5d235b315a19",
    "eigh_v1": None,  # 待填：v1 的 problemId 尚未记录
}

API = "https://cann-elec.gccorg.com/api/ranking.php?problemId={pid}"

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT_DIR = os.path.abspath(os.path.join(HERE, "..", "..", "research"))

LOG1_5 = math.log(1.5)

# Windows 控制台默认 GBK，中文队名会乱码 —— 强制 utf-8 输出。
try:
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass


def fetch(problem_id, retries=6, timeout=60):
    url = API.format(pid=problem_id)
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0",
                    "Referer": "https://cann-elec.gccorg.com/",
                    "Accept": "application/json,*/*",
                },
            )
            raw = urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8", "replace")
            if len(raw) > 1000:
                return raw
            last = "short response (%d B)" % len(raw)
        except Exception as exc:  # noqa: BLE001 - 网络层什么都可能抛
            last = "%s: %s" % (type(exc).__name__, exc)
        print("[retry %d/%d] %s" % (attempt + 1, retries, last), file=sys.stderr)
        time.sleep(3)
    raise SystemExit("fetch failed: %s" % last)


def cell_score(ours_us, tbest_us):
    """官方计分公式（已用 252 个数字验证，最大误差 0.005，无封顶）。"""
    if not ours_us or not tbest_us:
        return 0.0
    return 100.0 / (1.0 + math.log(ours_us / tbest_us) / LOG1_5)


def report(j, quiet=False):
    tb = {t["id"]: t["tbest"] for t in j["testcases"]}
    order = [t["id"] for t in j["testcases"]]
    rows = j["rows"]

    # 公式自检
    worst = (0.0, None)
    checked = 0
    for r in rows:
        if r.get("status") != "Pass" or not r.get("results"):
            continue
        tm = {c["testcaseId"]: c.get("time") for c in r["results"]}
        if len(tm) != len(order):
            continue
        s = sum(cell_score(tm.get(tid), tb[tid]) for tid in order) / len(order)
        d = abs(s - r["score"])
        checked += 1
        if d > worst[0]:
            worst = (d, r.get("team"))
    if not quiet:
        print("updatedAt=%s  teams=%s  stat=%s" % (j.get("updatedAt"), j.get("total"), j.get("stat")))
        print("formula self-check: %d full-Pass rows, max |recomputed - actual| = %.5f  (worst: %s)"
              % (checked, worst[0], worst[1]))
        if worst[0] > 0.02:
            print("  !! formula mismatch -- do not trust derived numbers")

    if quiet:
        return

    print("\n=== top 10 ===")
    for r in rows[:10]:
        mark = "  <== us" if "Illll" in str(r.get("team", "")) else ""
        print("#%-2d %-26s %-14s %7s  %-5s %s%s"
              % (r["rank"], str(r.get("team"))[:26], str(r.get("submitter"))[:14],
                 r["score"], r.get("status"), r.get("createTime"), mark))

    # 我方逐格
    ours = None
    for r in rows:
        if "Illll" in str(r.get("team", "")) or r.get("submitter") == "spot_1Z":
            ours = r
            break
    if ours:
        print("\n=== our 12 cells (score %.4f) ===" % ours["score"])
        tm = {c["testcaseId"]: c for c in ours["results"]}
        print("%-5s %12s %14s %8s %8s" % ("case", "tbest", "ours", "ratio", "pts"))
        for i, tid in enumerate(order, 1):
            c = tm.get(tid, {})
            t = c.get("time")
            ratio = (tb[tid] / t) if t else float("nan")
            print("%-5d %12.2f %14.2f %8.4f %8.2f"
                  % (i, tb[tid], t or 0, ratio, cell_score(t, tb[tid])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="eigh_v2", choices=sorted(PROBLEMS))
    ap.add_argument("--raw", default=None, help="JSON 输出路径（默认写 ref/research/eigh_<problem>_raw.json）")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    pid = PROBLEMS[args.problem]
    if not pid:
        raise SystemExit("problem %r 的 problemId 还没记录" % args.problem)

    raw = fetch(pid)
    out = args.raw or os.path.join(DEFAULT_OUT_DIR, "eigh_%s_raw.json" % args.problem)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(raw)
    print("saved %s (%d B)" % (out, len(raw)))
    report(json.loads(raw), quiet=args.quiet)


if __name__ == "__main__":
    main()
