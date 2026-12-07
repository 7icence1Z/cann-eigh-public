import io
L=io.open("var_orig/linalg_eigh.cpp",encoding="utf-8",newline="").read().split("\n")
for i in range(7270,7300):
    print(i, L[i-1].rstrip()[:150])
