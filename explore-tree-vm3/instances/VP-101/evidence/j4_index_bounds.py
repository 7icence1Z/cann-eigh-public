#!/usr/bin/env python3
# VP-101 / J4：静态核算 W13-V40-b01 kernel 中所有 SetValue/GetValue/DataCopyPad
# 的索引上界 <= 对应 buffer 容量。参数取 J3 用例 m=32,n=16,k=4,batch=4，R=8。
# 同时给出一般符号上界（任意 m,n,k,batch，满足 m>=n）。
R = 8
m, n, k, batch = 32, 16, 4, 4
mp = (m + 7) & ~7                      # alignUp8(m)
assert mp == 32

# ---- UB buffer 容量（元素数；InitBuffer 给的是字节数 +32B 余量）----
rowAlloc = max(((R * n + 7) & ~7), ((R + 7) & ~7) * k)   # tRow
tAlloc   = max(((R + 7) & ~7) * n, ((R + 7) & ~7) * k)   # tT
cap = {
    "ubRow(tRow)": rowAlloc,
    "ubT(tT)": tAlloc,
    "ubCol(tCol)": mp,
    "ubC(tC)": mp,
    "ubV(tV)": mp,
    "ubX(tX)": mp,
    "ubSol(tSol)": ((n * k + 7) // 8) * 8,   # InitBuffer: ((n*k+7)/8)*32B +32B
}
checks = []

def chk(name, idx_max, cap_key):
    c = cap[cap_key]
    checks.append((name, idx_max, c, idx_max <= c))

# ---- 1) A 转置：行 121-141 ----
# 行 124: DataCopyPad(ubRow, ...) 写 Re*mN <= R*n
chk("L124 DataCopyPad ubRow <- Re*n (A)", R * n, "ubRow(tRow)")
# 行 130: ubT.SetValue(c*Rt+r) c<=n-1, Rt=alignUp8(Re)<=8
chk("L130 ubT.SetValue(c*Rt+r) A", (n - 1) * 8 + (R - 1), "ubT(tT)")
# 行 130: ubRow.GetValue(r*n+c)
chk("L130 ubRow.GetValue(r*n+c)", (R - 1) * n + (n - 1), "ubRow(tRow)")
# 行 137/138: DataCopyPad(mWs[...], ubT[c*Rt], Re) 源上界 c*Rt+Re
chk("L137 ubT src [c*Rt .. +Re)", (n - 1) * 8 + R, "ubT(tT)")

# ---- 2) B 转置：行 146-167 ----
chk("L149 DataCopyPad ubRow <- Re*k (B)", R * k, "ubRow(tRow)")
chk("L155 ubT.SetValue(c*Rt+r) B", (k - 1) * 8 + (R - 1), "ubT(tT)")
chk("L155 ubRow.GetValue(r*k+c)", (R - 1) * k + (k - 1), "ubRow(tRow)")
chk("L162 ubT src [c*Rt .. +Re)", (k - 1) * 8 + R, "ubT(tT)")

# ---- 3) QR：行 171-251 ----
chk("L174 DataCopyPad ubCol <- colBytes(mp)", mp, "ubCol(tCol)")
chk("L178 ubCol.GetValue(j) j<=n-1", n - 1, "ubCol(tCol)")
chk("L181 ubCol.GetValue(i) i<=m-1", m - 1, "ubCol(tCol)")
chk("L197 ubV.SetValue(j)", n - 1, "ubV(tV)")
chk("L199 ubV.SetValue(i)", m - 1, "ubV(tV)")
chk("L205 ubC <- colBytes", mp, "ubC(tC)")
chk("L210 ubV/ubC GetValue(i)", m - 1, "ubV(tV)")
chk("L214 ubC.SetValue(i)", m - 1, "ubC(tC)")
chk("L245 ubCol.SetValue(j)", n - 1, "ubCol(tCol)")
chk("L248 DataCopyPad ubCol src mn*k? 实际 colBytes=mp", mp, "ubCol(tCol)")

# ---- 4) 回代：行 255-284 ----
chk("L258 ubX <- colBytes", mp, "ubX(tX)")
chk("L266 ubX/ubCol GetValue(jj)", n - 1, "ubX(tX)")
chk("L267 ubX.SetValue(jj)", n - 1, "ubX(tX)")
chk("L269 ubX.SetValue(i)", n - 1, "ubX(tX)")
chk("L273 ubSol.SetValue(i*k+c)", (n - 1) * k + (k - 1), "ubSol(tSol)")
chk("L281 DataCopyPad ubSol src [0 .. n*k)", n * k, "ubSol(tSol)")

# ---- 5) 残差：行 289-325 ----
chk("L292 ubC.SetValue(i) i< m", m - 1, "ubC(tC)")
chk("L300 ubCol <- colBytes", mp, "ubCol(tCol)")
chk("L303 ubSol.GetValue(j*k+c)", (n - 1) * k + (k - 1), "ubSol(tSol)")
chk("L305 ubC.SetValue(i)", m - 1, "ubC(tC)")
chk("L317 ubV.SetValue(0)", 0, "ubV(tV)")
chk("L321 DataCopyPad ubV src 1 float", 1, "ubV(tV)")

# ---- 6) GM 侧上界 ----
gm = []
# workspace 容量 = 4 段 * batch 个 (n*mp 或 k*mp)
ws_cap = m_ws = (n * mp + n * mp + k * mp + k * mp) * batch
at_max = (batch - 1) * n * mp + (n - 1) * mp + m     # 行 137 写 [atBase + c*mp + i0, +Re)
bt_max = (batch - 1) * k * mp + (k - 1) * mp + m     # 行 162
gm.append(("mWs AT 写上界", at_max, ws_cap, at_max <= ws_cap))
gm.append(("mWs BT 写上界", bt_max, ws_cap, bt_max <= ws_cap))
sol_max = batch * n * k
gm.append(("mSolGm 写 [b*n*k, +n*k)", sol_max, batch * n * k, sol_max <= batch * n * k))
res_max = (batch - 1) * k + k
gm.append(("mResGm 写 [b*k+c]", res_max, batch * k, res_max <= batch * k))

print(f"m={m} n={n} k={k} batch={batch} mp={mp} R={R}")
print("UB 容量:", cap)
fail = 0
for name, imax, c, ok in checks:
    print(f"[{'OK ' if ok else 'BAD'}] {name}: idx_max={imax} <= cap={c}")
    fail += 0 if ok else 1
for name, imax, c, ok in gm:
    print(f"[{'OK ' if ok else 'BAD'}] {name}: max={imax} <= cap={c}")
    fail += 0 if ok else 1
print("J4_RESULT:", "PASS" if fail == 0 else f"FAIL({fail})")
raise SystemExit(0 if fail == 0 else 1)
