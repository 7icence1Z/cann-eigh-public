# -*- coding: utf-8 -*-
"""w571y_negctrl / analyze.py —— 从 results.json 复算出报告里的每一张表。

用法：py -3 analyze.py > logs/analysis.txt
输出（stdout）全是 markdown 片段，正文里直接抄，保证文档里的数字可追溯。
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nclib as N            # noqa: E402
import hs571y as HS          # noqa: E402

R = json.load(open(HERE / "results.json", encoding="utf-8"))
FAM_ORDER = ["diag", "laplacian", "tridiag", "lap_iso", "diag_allzero", "banded2",
             "laplacian_noisy", "cluster", "random", "neg0_in", "neg0_diag"]
FAM_CN = {
    "diag": "对角（n/8 个精确 0）", "laplacian": "纯 1-D 路径 Laplacian",
    "tridiag": "一般三对角", "lap_iso": "Laplacian + 孤立顶点",
    "diag_allzero": "全零", "banded2": "带状 w=2",
    "laplacian_noisy": "laplacian + 5%/2% 噪声", "cluster": "簇谱 gap=2.5e-4 (k=2)",
    "random": "稠密随机对称", "neg0_in": "稠密随机 + 显式 -0",
    "neg0_diag": "对角 + 显式 -0",
}
MUST_BITE = {"diag", "laplacian", "tridiag"}


def w(s=""):
    print(s)


# ---------------------------------------------------------------- 表 A：N-6
def tab_negctrl():
    w("### 表 A  N-6 负向对照（判据换回 `Lane[sXn] == 0`）")
    w()
    w("| 族 | n | 格数 | `W` 位不等 | `V` 位不等 | `W` 全 NaN | 判 |")
    w("|---|---|---|---|---|---|---|")
    agg = {}
    for c in R["cells"]:
        d = agg.setdefault((c["fam"], c["n"]), dict(n=0, dw=0, dv=0, nan=0))
        d["n"] += 1
        d["dw"] += int(not c["var_E2n6_dW"]["eq"])
        d["dv"] += int(not c["var_E2n6_dV"]["eq"])
        d["nan"] += int(c["var_E2n6_n_nan_W"] == c["n"])
    tot = dict(n=0, dw=0, dv=0, nan=0)
    for key in [(f, n) for f in FAM_ORDER for n in (15, 16, 50, 64)]:
        if key not in agg:
            continue
        d = agg[key]
        for k in tot:
            tot[k] += d[k]
        mark = "🟥 报不等" if d["dw"] == d["n"] else ("⬜ 报相等（**无分辨力**）" if d["dw"] == 0 else "🟨 部分")
        w("| `%s` | %d | %d | %d | %d | %d | %s |"
          % (key[0], key[1], d["n"], d["dw"], d["dv"], d["nan"], mark))
    w("| **合计** | | **%d** | **%d** | **%d** | **%d** | |" % (tot["n"], tot["dw"], tot["dv"], tot["nan"]))
    w()
    # 必咬族单独汇总
    n_req = sum(1 for c in R["cells"] if c["fam"] in MUST_BITE)
    n_hit = sum(1 for c in R["cells"] if c["fam"] in MUST_BITE and c["n6_differs"])
    w("必咬族（diag / laplacian / tridiag）合计 **%d 格，%d 格报不等（%.1f%%）**。"
      % (n_req, n_hit, 100.0 * n_hit / n_req))
    w()


# ---------------------------------------------------------------- 表 B：正向
def tab_positive():
    w("### 表 B  正向对照（判据 = `Sm[R0] <= 0`）")
    w()
    w("| 族 | 格数 | `W`+`V` 位全等 | 基线题面通过 | E2 题面通过 |")
    w("|---|---|---|---|---|")
    tot = [0, 0, 0, 0]
    for f in FAM_ORDER:
        cs = [c for c in R["cells"] if c["fam"] == f]
        if not cs:
            continue
        eq = sum(1 for c in cs if c["ok_W_eq_base"] and c["ok_V_eq_base"])
        bp = sum(1 for c in cs if c["base_pass"])
        op = sum(1 for c in cs if c["var_E2ok_pass"])
        for i, v in enumerate([len(cs), eq, bp, op]):
            tot[i] += v
        w("| `%s` | %d | %d | %d | %d |" % (f, len(cs), eq, bp, op))
    w("| **合计** | **%d** | **%d** | **%d** | **%d** |" % tuple(tot))
    w()
    bad = R["verdict"]["positive_bad_cells"]
    if bad:
        w("位不等的格（全部 `%s`，共 %d 格）：" % (sorted(set(b["fam"] for b in bad)), len(bad)))
        w()
        w("| 族 | n | uplo | seed | `W` 不同元素 | `W` 总元素 | `V` 不同元素 |")
        w("|---|---|---|---|---|---|---|")
        for b in bad:
            w("| `%s` | %d | %d | %d | %d | %d | %d |"
              % (b["fam"], b["n"], b["uplo"], b["seed"], b["dW"]["neq"], b["dW"]["tot"],
                 b["dV"]["neq"]))
        w()
    w("与基线判据不一致的格（**基线自己就没过**，E2 位等故同样不过）：")
    w()
    w("| 族 | n | uplo | seed | 基线 lam / orth / recon 占用率 |")
    w("|---|---|---|---|---|")
    for c in R["cells"]:
        if not c["base_pass"]:
            w("| `%s` | %d | %d | %d | %.3g / %.3g / %.3g |"
              % (c["fam"], c["n"], c["uplo"], c["seed"],
                 c["base_lam_occ"], c["base_orth_occ"], c["base_recon_occ"]))
    w()


# ---------------------------------------------------------------- 表 C：普查
def tab_census():
    w("### 表 C  `-0.0` 普查（`Sm` 里的 `0x80000000`）")
    w()
    w("| 族 | n | `R0` 为 `-0` 的步 | 退化步 | 双零步 | 判据分歧步 | `xn`=NaN | "
      "矩阵 `-0` | 尾部 `-0` | 尾部非零元素 | `final_mat -0` |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    keys = ["R0(-0)", "degen", "dbl_zero", "mkz_disagree", "xn(NaN)", "mat(-0)", "tail(-0)",
            "tail(nz)", "final_mat(-0)"]
    grand = dict((k, 0) for k in keys)
    steps_grand = 0
    for f in FAM_ORDER:
        for n in (16, 64):
            cs = [c for c in R["census"] if c["fam"] == f and c["n"] == n]
            if not cs:
                continue
            s = {}
            for k in keys:
                s[k] = sum(int((c.get("var_E2c") or {}).get(k, 0)) for c in cs)
                grand[k] += s[k]
            steps_grand += sum(int((c.get("var_E2c") or {}).get("steps", 0)) for c in cs)
            w("| `%s` | %d | %d | %d | %d | %d | %d | %d | %d | %d | %d |"
              % (f, n, s["R0(-0)"], s["degen"], s["dbl_zero"], s["mkz_disagree"], s["xn(NaN)"],
                 s["mat(-0)"], s["tail(-0)"], s["tail(nz)"], s["final_mat(-0)"]))
    w("| **合计** | | **%d** | **%d** | **%d** | **%d** | **%d** | **%d** | **%d** | **%d** | **%d** |"
      % tuple(grand[k] for k in keys))
    w()
    w("普查总步数（退化步 + 正常步）= **%d**；其中 `R0` 是 `-0` 的 **%d 步**。"
      % (steps_grand, grand["R0(-0)"]))
    w()
    w("探针中性（带探针变体 vs 无探针变体，`W`/`V` 位模式）：")
    w()
    bad = []
    for c in R["census"]:
        for vc in ("var_basec", "var_E2c"):
            nu = c.get(vc + "_neutral") or {}
            if not (nu.get("W_eq") and nu.get("V_eq")):
                bad.append((c["fam"], c["n"], vc, nu))
    w("- 检查 %d 格 × 2 个探针变体 ⇒ 位不等 **%d** 例。%s"
      % (len(R["census"]), len(bad), "全部中性 ✅" if not bad else "见下 ❌"))
    for b in bad:
        w("  - `%s` n=%d %s %s" % (b[0], b[1], b[2], b[3]))
    w()
    w("`−0` 进了 `dS`/`eS`/`tS` 没有（只有输入自带 `−0` 的族才有机会）：")
    w()
    w("| 族 | n | 变体 | `dS(-0)` | `eS(-0)` | `tS(-0)` | `mat(-0)` 进 | `final_mat(-0)` 出 |")
    w("|---|---|---|---|---|---|---|---|")
    for f in ("neg0_in", "neg0_diag", "diag", "tridiag"):
        for n in (16, 64):
            for v in ("var_basec", "var_E2c"):
                s = {}
                cs = [c for c in R["census"] if c["fam"] == f and c["n"] == n]
                if not cs:
                    continue
                for k in ("dS(-0)", "eS(-0)", "tS(-0)", "mat(-0)", "final_mat(-0)"):
                    s[k] = sum(int((c.get(v) or {}).get(k, 0)) for c in cs)
                w("| `%s` | %d | `%s` | %d | %d | %d | %d | %d |"
                  % (f, n, "base" if v == "var_basec" else "E2", s["dS(-0)"], s["eS(-0)"],
                     s["tS(-0)"], s["mat(-0)"], s["final_mat(-0)"]))
    w()


# ---------------------------------------------------------------- 表 D：+0/-0 位差
def tab_neg0_detail():
    w("### 表 D  `neg0_diag` 上 `W` 的位差到底是什么（不是数值差）")
    w()
    exe, _ = N.build(HERE / "var_base")
    exb, _ = N.build(HERE / "var_E2ok")
    w("| n | seed | uplo | 不同下标 | base 位模式 | E2 位模式 | 数值差 |")
    w("|---|---|---|---|---|---|---|")
    for n in (15, 16):
        for seed in (12345,):
            A = N.FAMS["neg0_diag"](n, seed)
            Wa, _, _ = N.run(exe, A, 0)
            Wb, _, _ = N.run(exb, A, 0)
            ua = np.asarray(Wa, "<f4").ravel().view(np.uint32)
            ub = np.asarray(Wb, "<f4").ravel().view(np.uint32)
            idx = np.nonzero(ua != ub)[0]
            for i in idx[:6]:
                w("| %d | %d | 0 | %d | `0x%08x` | `0x%08x` | %.3g |"
                  % (n, seed, int(i), int(ua[i]), int(ub[i]),
                     abs(float(np.asarray(Wa, "<f4").ravel()[i]) - float(np.asarray(Wb, "<f4").ravel()[i]))))
    w()
    w("⇒ 差值恒为 `0x00000000` vs `0x80000000`（`+0` vs `-0`），**数值差恒等于 0**。")
    w()


# ---------------------------------------------------------------- 表 E：基线失败根因
def tab_basefail():
    w("### 表 E  基线自己失败的格：零特征值重数")
    w()
    w("| 族 | n | 输入 `λ` 中 `=0` 的个数 | 基线 lam 占用率 | 基线 orth 占用率 | 基线 recon 占用率 | 判据 |")
    w("|---|---|---|---|---|---|---|")
    for fam, n in [("diag", 15), ("diag", 16), ("diag", 50), ("diag", 64),
                   ("laplacian", 16), ("laplacian", 50), ("laplacian", 64),
                   ("lap_iso", 15), ("lap_iso", 16), ("tridiag", 16)]:
        A = N.FAMS[fam](n, 12345)
        lam = np.linalg.eigvalsh(np.asarray(A, np.float64))
        nz = int((np.abs(lam) <= 1e-12 * max(1.0, np.abs(lam).max())).sum())
        cs = [c for c in R["cells"] if c["fam"] == fam and c["n"] == n and c["uplo"] == 0
              and c["seed"] == 12345]
        if not cs:
            continue
        c = cs[0]
        w("| `%s` | %d | **%d** | %.3g | %.3g | %.3g | %s |"
          % (fam, n, nz, c["base_lam_occ"], c["base_orth_occ"], c["base_recon_occ"],
             "通过" if c["base_pass"] else "**不过**"))
    w()


# ---------------------------------------------------------------- 表 F：Select 极性
def tab_polarity():
    p = HERE / "logs" / "select_polarity.json"
    if not p.exists():
        return
    rows = json.load(open(p, encoding="utf-8"))
    w("### 表 F  `Select` 极性：判据正确但极性写反同样全灭")
    w()
    w("| 变体 | 判据 | `Select` 极性 | `diag` n=16 | `diag` n=64 | `tridiag` n=16 | `tridiag` n=64 |")
    w("|---|---|---|---|---|---|---|")
    name = {"var_base": ("标量（基线）", "—"), "var_E2ok": ("`Sm[R0]<=0`", "mask 真取回退值"),
            "var_E2inv": ("`Sm[R0]<=0`", "**写反**"), "var_E2n6": ("`Lane[sXn]==0`", "mask 真取回退值")}
    for v in ("var_base", "var_E2ok", "var_E2inv", "var_E2n6"):
        cell = {}
        for r in rows:
            if r["v"] == v:
                cell[(r["fam"], r["n"])] = ("有限" if r["finite"] else "**NaN 全灭**")
        w("| `%s` | %s | %s | %s | %s | %s | %s |"
          % (v, name[v][0], name[v][1],
             cell.get(("diag", 16), "?"), cell.get(("diag", 64), "?"),
             cell.get(("tridiag", 16), "?"), cell.get(("tridiag", 64), "?")))
    w()


if __name__ == "__main__":
    import io
    buf = io.StringIO()
    _p = print

    def print(*a, **k):          # noqa: F811  —— 同时写 stdout 与缓冲区
        _p(*a, **k, file=buf)
        _p(*a, **k)

    w("<!-- 本文件由 analyze.py 从 results.json 复算生成，请勿手改数字 -->")
    w()
    tab_negctrl()
    tab_positive()
    tab_census()
    tab_neg0_detail()
    tab_basefail()
    tab_polarity()
    (HERE / "logs" / "analysis.txt").write_text(buf.getvalue(), encoding="utf-8")
