#!/usr/bin/env python3
"""npz2bin.py — 用纯标准库（无 numpy）把 local/ref/*.npz 里的 A/B/sol 抽成裸二进制，
供 sim_qr --validate 做「算法语义」对拍（numpy.linalg.lstsq gels 的 golden）。

用法: python3 npz2bin.py <in.npz> <out.bin>
二进制格式(小端): int32 m,n,k | f64 A[m*n] (row-major) | f64 B[m*k] | f64 sol[n*k]
"""
import struct
import sys
import zipfile


def read_npy(raw: bytes):
    assert raw[:6] == b"\x93NUMPY", "not npy"
    major = raw[6]
    if major == 1:
        hlen = struct.unpack("<H", raw[8:10])[0]
        hdr = raw[10:10 + hlen].decode("latin1")
        off = 10 + hlen
    else:
        hlen = struct.unpack("<I", raw[8:12])[0]
        hdr = raw[12:12 + hlen].decode("latin1")
        off = 12 + hlen
    d = eval(hdr, {"False": False, "True": True})  # header is a python dict literal
    descr, shape, fortran = d["descr"], d["shape"], d["fortran_order"]
    assert not fortran, "fortran order unsupported"
    assert descr in ("<f8", "f8"), descr
    cnt = 1
    for s in shape:
        cnt *= s
    vals = struct.unpack("<%dd" % cnt, raw[off:off + 8 * cnt])
    return shape, list(vals)


def main():
    npz, out = sys.argv[1], sys.argv[2]
    want = {"A": None, "B": None, "solution": None}
    with zipfile.ZipFile(npz) as z:
        for name in z.namelist():
            key = name[:-4] if name.endswith(".npy") else name
            if key in want:
                want[key] = read_npy(z.read(name))
    for key in want:
        if want[key] is None:
            raise SystemExit(f"{npz}: missing array {key}")
    def slice0(shape, vals):
        """batch 维（3-D [batch,m,n]）只取第 0 个 slice；2-D 原样。"""
        if len(shape) == 3:
            per = shape[1] * shape[2]
            return shape[1:], vals[:per]
        return shape, vals

    (m, n), A = slice0(*want["A"])
    (m2, k), B = slice0(*want["B"])
    (n2, k2), sol = slice0(*want["solution"])
    assert m == m2 and n == n2 and n2 == n and k == k2, (m, n, k, m2, n2, k2)
    with open(out, "wb") as f:
        f.write(struct.pack("<iii", m, n, k))
        f.write(struct.pack("<%dd" % len(A), *A))
        f.write(struct.pack("<%dd" % len(B), *B))
        f.write(struct.pack("<%dd" % len(sol), *sol))
    print(f"{npz} -> {out}: m={m} n={n} k={k} |A|={len(A)} |B|={len(B)} |sol|={len(sol)}")


if __name__ == "__main__":
    main()
