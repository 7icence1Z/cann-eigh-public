import hashlib, io
R = r"D:\cann2026\ref\research\w571y_hostsim"
def rd(p): return io.open(R + "\\" + p, "rb").read()
def wr(p, b): io.open(R + "\\" + p, "wb").write(b)

o = rd(r"var_orig\linalg_eigh.cpp")
print("orig bytes", len(o), "md5", hashlib.md5(o).hexdigest())

old = b"constexpr bool    kSmallALine     = true;"
new = b"constexpr bool    kSmallALine    = false;"   # 只吃一个空格，字节数不变
assert o.count(old) == 1
assert len(new) == len(old), (len(new), len(old))
b = o.replace(old, new)
assert len(b) == len(o)
wr(r"var_B\linalg_eigh.cpp", b)
print("B   bytes", len(b), "md5", hashlib.md5(b).hexdigest())

o4799 = b"if (kmax >= 3) {"
o4276 = b"if (e - s >= 3) {"
assert o.count(o4799) == 1 and o.count(o4276) == 1
ba = b.replace(o4799, b"if (kmax >= 2) {").replace(o4276, b"if (e - s >= 2) {")
assert len(ba) == len(o)
wr(r"var_BA\linalg_eigh.cpp", ba)
print("BA  bytes", len(ba), "md5", hashlib.md5(ba).hexdigest())

# var_A：只打两处闸门（kSmallALine 保持 true），用来单测修法 A
wr(r"var_A\linalg_eigh.cpp", ba.replace(new, old))
print("A   bytes", len(ba), "md5", hashlib.md5(ba.replace(new, old)).hexdigest())

for name, x in (("B", b), ("BA", ba), ("A", ba.replace(new, old))):
    diffs = [i for i in range(len(o)) if o[i] != x[i]]
    lines = sorted({o[:i].count(b"\n") + 1 for i in diffs})
    print(name, "diff bytes:", len(diffs), "lines:", lines)
    for ln in lines:
        L = o.split(b"\n")[ln-1]
        print("   old", ln, L.decode())
        print("   new", ln, x.split(b"\n")[ln-1].decode())
