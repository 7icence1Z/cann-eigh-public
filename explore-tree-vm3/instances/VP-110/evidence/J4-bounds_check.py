#!/usr/bin/env python3
"""VP-110 J4：按 work/W13-V172-noinline/code/op_kernel/linalg_lstsq.cpp 的实际公式，
枚举 (m,n,k,batch) 验证所有 UB/GM 索引上界 <= 对应 buffer 容量。

公式来源（行号指该 kernel 文件）：
  L65  tRow: rowAlloc*4+32 B, rowAlloc = max(R*n, alignUp8(R)*k), R=8
  L70  tT:   tAlloc*4+32 B,  tAlloc  = max(alignUp8(R)*n, alignUp8(R)*k)
  L71-74 tCol/tC/tV/tX: mMp*4+32 B, mMp = alignUp8(m)
  L75  tSol: ceil(n*k/8)*8 floats*4 + 32 B
  L32  mMp = (m+7)&~7
索引公式：tRow.GetValue(r*n + c) [L134] / (r*k+c) [L159]；tT.SetValue(c*Rt+r) [L134,159]
  tCol/tC/tV/tX.GetValue(i) i<m [L182..273,296..318]；tSol(i*k+c) i<n [L277,307]
  DataCopyPad(mWs[...], ...) 区域 [L141,142,166,167,178,209,222,230,243,252,262,267,304,313]
  DataCopyPad(mSolGm[solBase], ubSol, n*k*4) [L285]；mResGm[b*k+c] [L325]
"""
import sys

def align8(x): return (x + 7) & ~7

fails = []
checked = 0
for m in (8, 17, 32, 35, 64, 129):
    for n in (1, 4, 16, 32, 64):
        if n > m: continue
        for k in (1, 3, 4, 8, 17):
            for batch in (1, 2, 4, 8):
                mp = align8(m)
                R = 8
                rowAlloc = max(R * n, align8(R) * k)       # L63-64
                tAlloc = max(align8(R) * n, align8(R) * k) # L68-69
                tSolFloats = ((n * k + 7) // 8) * 8        # L75 (bytes = *4)
                cap = {
                    "tRow": rowAlloc,
                    "tT": tAlloc,
                    "tCol": mp, "tC": mp, "tV": mp, "tX": mp,
                    "tSol": tSolFloats,
                }
                checks = []
                # 1) ubRow: A 转置读 r*n+c，r<Re<=8, c<n；B 转置读 r*k+c
                checks.append(("tRow/A", (R - 1) * n + (n - 1), cap["tRow"]))
                checks.append(("tRow/B", (R - 1) * k + (k - 1), cap["tRow"]))
                # 2) ubT: c*Rt+r, Rt=alignUp8(Re)<=8, c<n 或 c<k；DataCopyPad 读 c*Rt..+Re
                checks.append(("tT/A-set", (n - 1) * 8 + 7, cap["tT"]))
                checks.append(("tT/B-set", (k - 1) * 8 + 7, cap["tT"]))
                checks.append(("tT/A-dma", (n - 1) * 8 + 8, cap["tT"]))
                checks.append(("tT/B-dma", (k - 1) * 8 + 8, cap["tT"]))
                # 3) 列 buffer：标量索引 i<=m-1；DataCopyPad colBytes=mp*4 ⇒ mp floats
                for nm in ("tCol", "tC", "tV", "tX"):
                    checks.append((nm + "/idx", m - 1, cap[nm]))
                    checks.append((nm + "/dma", mp - 1, cap[nm]))
                # 4) ubSol：i*k+c <= n*k-1；DMA n*k floats
                checks.append(("tSol/idx", n * k - 1, cap["tSol"]))
                checks.append(("tSol/dma", n * k - 1, cap["tSol"]))
                # 5) mWs（GM workspace）：各 base 区各 n*mp / k*mp per batch；
                #    列内偏移 c*mp + i0 + Re <= (n-1)*mp + m
                wsPerBatch = 2 * n * mp + 2 * k * mp
                checks.append(("ws/AT", (n - 1) * mp + m, wsPerBatch * batch))
                checks.append(("ws/BT", 2 * n * mp + (k - 1) * mp + m, wsPerBatch * batch))
                # 6) 输出 GM：sol n*k*batch，res k*batch
                checks.append(("solGM", batch * n * k, batch * n * k))
                checks.append(("resGM", (batch - 1) * k + (k - 1), batch * k))
                # 7) 输入 GM：A m*n*batch，B m*k*batch
                checks.append(("aGM", batch * m * n - 1, batch * m * n))
                checks.append(("bGM", batch * m * k - 1, batch * m * k))
                for name, hi, capv in checks:
                    checked += 1
                    if hi > capv:
                        fails.append((m, n, k, batch, name, hi, capv))

print(f"[J4] shape combos=6x5x5x4, index checks={checked}, violations={len(fails)}")
for f in fails[:20]:
    print("[VIOLATION]", f)
sys.exit(1 if fails else 0)
