import io, re
src = io.open("var_orig/linalg_eigh.cpp", encoding="utf-8", newline="").read()
lines = src.split("\n")
pat = re.compile(r"^(?:__aicore__\s+)?(?:inline\s+|static\s+|constexpr\s+|template\s*<[^>]*>\s*)*([A-Za-z_][\w:<>, ]*?)\b([A-Za-z_]\w*)\s*\(")
out=[]
for i,l in enumerate(lines):
    if l.startswith("__aicore__") and "(" in l:
        out.append((i+1, l.strip()[:110]))
print("count __aicore__ definitions:", len(out))
for ln,t in out: print(ln, t)
