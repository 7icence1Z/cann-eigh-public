import io
L=io.open("var_orig/linalg_eigh.cpp",encoding="utf-8",newline="").read().split("\n")
for i in range(7460,7546):
    t=L[i-1].rstrip()
    if t.strip().startswith(("if","}","else","M1D","DataCopyPad(g","SetFlag","WaitFlag")) or t.count("{")!=t.count("}"):
        print(i, t[:110])
