p = "eigh_big.h"
lines = open(p, encoding="utf-8").read().split("\n")
out, i, n = [], 0, len(lines)
while i < n:
    if lines[i].strip().startswith("#ifdef EIGH_BIG_TRACE"):
        i += 1
        while i < n and lines[i].strip() != "#endif":
            i += 1
        i += 1
        continue
    out.append(lines[i]); i += 1
open(p, "w", encoding="utf-8", newline="").write("\n".join(out))
print("trace blocks removed, lines:", n, "->", len(out))
