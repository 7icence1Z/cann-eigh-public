import io
L=io.open("var_orig/linalg_eigh.cpp",encoding="utf-8",newline="").read().split("\n")
for a,b,tag in ((6672,6862,"M1DTridiagBulkF32"),):
    hits=[(i+1,L[i].strip()) for i in range(a,b) if "tile" in L[i]]
    print(tag,"tile refs:",len(hits))
    for ln,t in hits[:20]: print("  ",ln,t[:120])
