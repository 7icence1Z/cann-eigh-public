# -*- coding: utf-8 -*-
"""driver.py -- W571y PITCH 设计的 hostsim A/B 对拍。

工况：n in {16,50,64,200,256} x uplo in {0,1} x family in {random,cluster,laplacian}
变体：var_base / var_pitch / var_notrans / var_kcs129（每个数字旁打印 kernel md5）

对拍口径：
  * 与 scipy 的数值判据（lam_err / orth / pr_sign）—— 每个变体各自独立算
  * 变体 vs base 的**逐字节**比较（W 与 V 的 float32 原始字节）——
    max|dlam| 必须是 0.0，V 必须 bit-identical（这是「零风险」的真正判据）
"""
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

TOOLS = Path(r"D:\cann2026\ref\tools")
sys.path.insert(0, str(TOOLS / "hostsim_c255"))
sys.path.insert(0, str(TOOLS / "acc_reconcile"))

import run as R                      # noqa: E402
from common import make_family       # noqa: E402

HERE = Path(__file__).resolve().parent
VARIANTS = ["base", "pitch", "notrans", "kcs129", "perm", "pitchperm"]
NS = [16, 50, 64, 200, 256]
BATCH = {16: 1, 50: 3, 64: 1, 200: 2, 256: 4}
UPLOS = [0, 1]
FAMILIES = ["random", "cluster", "laplacian"]
FAM_MODE = {"random": 0, "cluster": 1, "laplacian": 9}
SEED = 12345


def md5_of(p):
    return hashlib.md5(p.read_bytes()).hexdigest().upper()


def write_matrix(path, family, n, batch, seed):
    """把 batch 个 family 矩阵按 host_main 的布局写成 n*batch*n float32。"""
    mats = []
    for b in range(batch):
        mats.append(make_family(family, n, seed + 1000 * b))
    np.concatenate([m.reshape(-1) for m in mats]).astype("<f4").tofile(path)


def main():
    out = HERE / "ab_results.json"
    md5 = {v: md5_of(HERE / ("var_" + v) / "linalg_eigh.cpp") for v in VARIANTS}
    print("kernel md5:")
    for v in VARIANTS:
        print("  %-8s %s" % (v, md5[v]))
    sys.stdout.flush()

    tmpmat = Path(tempfile.gettempdir()) / "w571y_mat.f32"
    tmpout = Path(tempfile.gettempdir()) / "w571y_out.bin"
    recs = []
    for fam in FAMILIES:
        for n in NS:
            batch = BATCH[n]
            if fam == "laplacian":
                write_matrix(tmpmat, fam, n, batch, SEED)
                os.environ["EIGH_MATRIX_FILE"] = str(tmpmat)
            else:
                os.environ.pop("EIGH_MATRIX_FILE", None)
            for uplo in UPLOS:
                row = {"n": n, "batch": batch, "uplo": uplo, "family": fam}
                for v in VARIANTS:
                    ok, msg = R.build_and_run(HERE / ("var_" + v), n, batch, uplo,
                                              FAM_MODE[fam], SEED, tmpout)
                    if not ok:
                        row[v] = {"ok": False, "msg": msg[:600]}
                        print("!! %-8s n=%3d uplo=%d %-9s 运行失败: %s"
                              % (v, n, uplo, fam, msg.splitlines()[0][:160]))
                        sys.stdout.flush()
                        continue
                    n2, b2, A, W, V = R.load_out(tmpout)
                    pr_raw, pr_sign, lam_err, orth, recon, fin, worst = R.score(
                        A, W, V, n2, b2)
                    row[v] = {"ok": True, "W": W.tobytes().hex() if W.size < 4096 else None,
                              "Wh": hashlib.md5(W.tobytes()).hexdigest(),
                              "Vh": hashlib.md5(V.tobytes()).hexdigest(),
                              "pr_sign": pr_sign, "pr_raw": pr_raw,
                              "lam_err": lam_err, "orth": orth, "recon": recon,
                              "fin": fin}
                recs.append(row)
                b = row["base"]["pr_sign"] if row["base"]["ok"] else float("nan")
                cells = []
                for v in VARIANTS[1:]:
                    r = row[v]
                    if not r["ok"]:
                        cells.append("%s=ERR" % v)
                        continue
                    same = (r["Vh"] == row["base"]["Vh"] and r["Wh"] == row["base"]["Wh"])
                    cells.append("%s=%.5f%s" % (v, r["pr_sign"], "" if same else "!bitdiff"))
                print("n=%3d up=%d %-9s | base pr_sign=%.5f lam=%.1e orth=%.1e | %s"
                      % (n, uplo, fam, b, row["base"]["lam_err"], row["base"]["orth"],
                         "  ".join(cells)))
                sys.stdout.flush()
    out.write_text(json.dumps({"md5": md5, "records": recs}, indent=1), encoding="utf-8")
    print("\nwrote", out)


if __name__ == "__main__":
    main()
