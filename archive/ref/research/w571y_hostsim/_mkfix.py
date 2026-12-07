import shutil, hashlib, os
from pathlib import Path
SRC = Path(r'D:\cann2026\work\w607\pkg_vT\op_kernel\linalg_eigh.cpp')
DST = Path(r'D:\cann2026\ref\research\w571y_hostsim\var_FIXM')
DST.mkdir(parents=True, exist_ok=True)
b = SRC.read_bytes()
print("orig md5", hashlib.md5(b).hexdigest().upper(), "len", len(b))
old = b"        if (pad == n) {\r\n" if b"\r\n" in b else b"        if (pad == n) {\n"
i = b.find(b"if (pad == n) {")
print("occurrences of 'if (pad == n) {':", b.count(b"if (pad == n) {"))
# locate the exact one inside M1DS0FillUb (the one followed by 4-row Muls)
j = b.find(b"for (int64_t g = 0; g < n; g += 4)")
print("batch-4 loop at byte", j)
k = b.rfind(b"if (pad == n) {", 0, j)
print("preceding guard at byte", k, repr(b[k-40:k+40]))
assert j > 0 and 0 < k < j
seg = b[k:k+len(b"if (pad == n) {")]
nb = b[:k] + b"if (pad == n && wSt == pad) {" + b[k+len(seg):]
assert len(nb) == len(b) + len(b" && wSt == pad"), (len(nb), len(b))
(DST / 'linalg_eigh.cpp').write_bytes(nb)
for f in ('linalg_eigh_tiling.h','tiling_key_linalg_eigh.h'):
    shutil.copyfile(SRC.parent / f, DST / f)
print("new md5", hashlib.md5(nb).hexdigest().upper(), "len", len(nb))
print("patched line:", nb[k-60:k+80].decode('utf-8', 'replace').replace('\n','\\n'))