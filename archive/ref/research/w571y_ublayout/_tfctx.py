import io
L=io.open("var_orig/linalg_eigh.cpp",encoding="utf-8",newline="").read().split("\n")
for lo,hi in ((75,100),(450,480)):
    for i in range(lo,hi+1):
        t=L[i-1].rstrip()
        if t.strip():
            print(i, t[:130])
    print("...")
