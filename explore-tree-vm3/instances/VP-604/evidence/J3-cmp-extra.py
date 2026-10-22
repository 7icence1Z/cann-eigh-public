import struct, hashlib, pathlib
d = pathlib.Path("/tmp/vm3-VP-604-dump/sol_ex")
sol = {v: (d/f"{v}.sol.bin").read_bytes() for v in ("base","r4","r16","r32")}
print("## extra shape m=100 n=32 k=2 batch=2 —— 覆盖尾部块路径 (Re<R for R=16/32) 与 mMp=104")
print("## sha256 (kernel solution, 128 float = 512 B)")
for v,b in sol.items():
    print(f"  {v:5s} {hashlib.sha256(b).hexdigest()}  len={len(b)}")
for v in ("r4","r16","r32"):
    n=min(len(sol["base"]),len(sol[v]))
    diffs=[i for i in range(n) if sol["base"][4*i:4*i+4]!=sol[v][4*i:4*i+4]]
    print(f"  base vs {v:5s}: byte_diff_count={len(diffs)} first_diff={diffs[:5]}")
g = struct.unpack("<128d", (d/"golden.bin").read_bytes())
for v in ("base","r4","r16","r32"):
    x = struct.unpack("<128f", sol[v]); bad=[]
    for i,(xi,gi) in enumerate(zip(x,g)):
        if abs(xi-gi) > 1e-4+1e-4*abs(gi): bad.append(i)
    print(f"  {v:5s}: bad_sol={len(bad)} idx={bad}  (n*k-1 = {32*2-1}, batch=2 ⇒ 最后一个 batch 的末 slot)")
res = {v: struct.unpack("<12f", (d/f"{v}.res.bin").read_bytes()) for v in ("base","r4","r16","r32")}
for v in ("r4","r16","r32"):
    same = all(struct.pack("<f",a)==struct.pack("<f",b) for a,b in zip(res["base"],res[v]))
    print(f"  base vs {v:5s}: bit_identical(res)={same} res[0:4]={res['base'][:4]}")
