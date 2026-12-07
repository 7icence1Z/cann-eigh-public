import json,urllib.request,ssl
C=ssl.create_default_context(); C.check_hostname=False; C.verify_mode=ssl.CERT_NONE
P={"swiglu":"6ab0f890b0477ec41e3146a7","treeline":"6ab0f969b0477ec41e31c112",
"firecand":"6ab0fb08b0477ec41e32a670","safetybelt":"6ab0fd36b0477ec41e33e401",
"splineconv":"6ab0fdcab0477ec41e342fc6","det":"6ab0fe98b0477ec41e34a06e",
"eigh":"6ab0ff0ab0477ec41e34ea53","lstsq":"6ab0ff69b0477ec41e3515bc",
"pinv":"6ab10035b0477ec41e358e1a","solve":"6ab10091b0477ec41e35b5cc"}
print(f"{'题':<12}{'提交':>5}{'Pass':>6}{'WA':>5}{'RE':>4}{'CE':>4}{'Fail':>5} | {'#1分':>7}{'#1 tmax':>10} {'#8分':>7}")
for name,pid in P.items():
    try:
        u=f"https://cannjudge.cn/api/problems/{pid}/ranking?page=1&size=100"
        d=json.load(urllib.request.urlopen(u,context=C,timeout=30))
        rows=d.get('rows') or []
        from collections import Counter
        c=Counter(r.get('status') for r in rows)
        def sc(i):
            return rows[i].get('score') if i<len(rows) else None
        def tm(i):
            r=rows[i] if i<len(rows) else {}
            t=[x.get('time') for x in (r.get('result') or [])]
            return max(t) if t else None
        print(f"{name:<12}{d.get('total',0):>5}{c.get('Pass',0):>6}{c.get('Wrong Answer',0):>5}"
              f"{c.get('Runtime Error',0):>4}{c.get('Compile Error',0):>4}{c.get('Fail',0):>5} | "
              f"{str(sc(0)):>7}{str(tm(0)):>10} {str(sc(7)):>7}")
    except Exception as e:
        print(f"{name:<12} ERR {e}")
