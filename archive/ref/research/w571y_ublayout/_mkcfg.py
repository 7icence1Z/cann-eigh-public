import io, os, hashlib
src=io.open("var_orig/linalg_eigh.cpp",encoding="utf-8",newline="").read()
a="constexpr bool    kSmallUb        = true;"
b="constexpr bool    kSmallUb        = false;"
c="constexpr bool    kSmallALine     = true;"
d="constexpr bool    kSmallALine     = false;"
assert a in src and c in src
out=src.replace(a,b,1).replace(c,d,1)
os.makedirs("var_cfg",exist_ok=True)
io.open("var_cfg/linalg_eigh.cpp","w",encoding="utf-8",newline="").write(out)
for f in ("linalg_eigh_tiling.h","tiling_key_linalg_eigh.h"):
    io.open("var_cfg/"+f,"w",encoding="utf-8",newline="").write(io.open("var_orig/"+f,encoding="utf-8",newline="").read())
print("var_cfg md5", hashlib.md5(out.encode("utf-8")).hexdigest())
