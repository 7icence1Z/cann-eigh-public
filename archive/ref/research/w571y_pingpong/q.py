import re,sys
from pathlib import Path
p=Path("gcov/n64_n50_n15_n16_linalg_eigh.cpp.gcov")
rows=[]
for ln in p.read_text(encoding="utf-8",errors="replace").splitlines():
    m=re.match(r"\s*([-\d#=]+):\s*(\d+):(.*)$",ln)
    if not m: continue
    c=m.group(1)
    try: cnt=int(c)
    except ValueError: cnt=0
    rows.append((int(m.group(2)),cnt,m.group(3)))
pats=["k + 2 < n","SetFlag<HardEvent::V_S>(evS)","SetFlag<HardEvent::S_V>(evS)","M1DALineSolve(","M1DSmallQL(","M1DALineInvit(","kInvitMaxClus","for (int64_t k = n - 3",".GetValue("]
for pat in pats:
    print("### "+pat)
    for no,cnt,src in rows:
        if pat in src:
            print(f"   :{no:<5d} x{cnt:<8d} {src.strip()[:100]}")
