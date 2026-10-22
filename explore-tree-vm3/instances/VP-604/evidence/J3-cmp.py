import struct, hashlib, sys, pathlib
d = pathlib.Path("/tmp/vm3-VP-604-dump/sol")
sol = {v: (d/f"{v}.sol.bin").read_bytes() for v in ("base","r4","r16","r32")}
print("## sha256 (kernel solution, 256 float = 1024 B)")
for v, b in sol.items():
    print(f"  {v:5s} {hashlib.sha256(b).hexdigest()}  len={len(b)}")
print()
print("## bit 级逐元素对比（不解释为 float，直接比较 4 字节）")
ref = sol["base"]
for v in ("r4","r16","r32"):
    b = sol[v]
    n = min(len(ref), len(b))
    diffs = [i for i in range(n) if ref[4*i:4*i+4] != b[4*i:4*i+4]]
    print(f"  base vs {v:5s}: n={n}  byte_diff_count={len(diffs)}  first_diff_idx={diffs[:5]}")
print()
print("## 与 fp64 golden 对比（看 bad_sol=1 落在哪个索引）")
g = struct.unpack("<256d", (d/"golden.bin").read_bytes())
for v in ("base","r4","r16","r32"):
    x = struct.unpack("<256f", sol[v])
    bad = []
    worst = (0.0, -1)
    for i,(xi,gi) in enumerate(zip(x,g)):
        err = abs(xi-gi); lim = 1e-4 + 1e-4*abs(gi)
        if err > lim: bad.append(i)
        m = err/lim
        if m > worst[0]: worst = (m, i)
    print(f"  {v:5s}: bad_sol={len(bad)} idx={bad} worst_margin={worst[0]:.3f}@i={worst[1]}")
    print(f"         x[255]={x[255]!r} golden[255]={g[255]!r}   (n*k-1 = 255)")
print()
print("## residuals 对比（12 float = batch*k + 8 pad）")
res = {v: struct.unpack("<12f", (d/f"{v}.res.bin").read_bytes()) for v in ("base","r4","r16","r32")}
for v in ("r4","r16","r32"):
    same = all(struct.pack("<f", a) == struct.pack("<f", b) for a,b in zip(res["base"], res[v]))
    print(f"  base vs {v:5s}: bit_identical(res)={same}  base[0:4]={res['base'][:4]}")
