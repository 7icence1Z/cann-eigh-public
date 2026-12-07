#!/usr/bin/env python3
"""交叉验证 host 形态：单线程 host + blocks=1（任务书指定的安全口径）
vs 多线程 host + blocks = op_host 真规则(20/40)（判题口径）。
用来看「换 host 会不会改变 pass/fail 判定」，以及两种口径是否逐位相同。
"""
import json
import sys

import numpy as np

import sb

NS = [1, 8, 16, 24, 40, 56, 64, 65, 72, 100, 128, 200, 255, 256, 257]
OUT = sb.HERE / "logs"


def main():
    st = str(sb.build(sb.HERE / "var_orig", host="st", aline=1))
    mt = str(sb.build(sb.HERE / "var_orig", host="mt", aline=1))
    print("%-4s %-2s %-8s %-8s %-22s %-22s %-6s" %
          ("n", "u", "st/1 判", "mt/20|40 判", "st lam/orth/recon occ", "mt lam/orth/recon occ", "逐位"))
    res = []
    for n in NS:
        A = sb.fam("random", n, 61000 + n)
        for u in (0, 1):
            rec = dict(n=n, u=u)
            out = {}
            for tag, exe, b in (("st", st, 1), ("mt", mt, sb.blockdim(n))):
                W, V, err = sb.run(exe, A, uplo=u, blocks=b, tag="h")
                if W is None:
                    out[tag] = dict(fail=True, err=err[:150])
                    continue
                j = sb.judge(A, u, W, V)
                o = sb.occ(j)
                out[tag] = dict(fail=sb.fail(j), lam=o["lam"], orth=o["orth"], recon=o["recon"],
                                W=W, V=V)
            same = "-"
            if "W" in out.get("st", {}) and "W" in out.get("mt", {}):
                ew, _ = sb.bits_equal(out["st"]["W"], out["mt"]["W"])
                ev, _ = sb.bits_equal(out["st"]["V"], out["mt"]["V"])
                same = "同" if (ew and ev) else ("W异" if not ew else "V异")
            rec.update(st_fail=out["st"].get("fail"), mt_fail=out["mt"].get("fail"),
                       st=dict((k, v) for k, v in out["st"].items() if k not in ("W", "V")),
                       mt=dict((k, v) for k, v in out["mt"].items() if k not in ("W", "V")),
                       bitwise=same)
            res.append(rec)
            f = lambda d: "FAIL" if d.get("fail") else "pass"
            g = lambda d, k: ("%.3g" % d.get(k, -1)) if "lam" in d else "-"
            print("%-4d %-2d %-8s %-8s %-22s %-22s %-6s" %
                  (n, u, f(out["st"]), f(out["mt"]),
                   "%s/%s/%s" % (g(out["st"], "lam"), g(out["st"], "orth"), g(out["st"], "recon")),
                   "%s/%s/%s" % (g(out["mt"], "lam"), g(out["mt"], "orth"), g(out["mt"], "recon")),
                   same), flush=True)
    (OUT / "host_compare.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    bad = [r for r in res if r["st_fail"] != r["mt_fail"]]
    print("判定不一致的格: %d %s" % (len(bad), [(r["n"], r["u"]) for r in bad]))
    nd = [r for r in res if r["bitwise"] != "同"]
    print("非同位的格: %s" % [(r["n"], r["u"], r["bitwise"]) for r in nd])
    return 0


if __name__ == "__main__":
    sys.exit(main())
