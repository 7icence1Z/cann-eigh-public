import io
doc=r'D:\cann2026\ref\research\W571y_SELFIMMOLATE_PREDICATE_SWEEP.md'
t=io.open(doc,encoding='utf-8').read()
red=io.open(r'D:\cann2026\ref\research\_tbl_red.md',encoding='utf-8').read().rstrip('\n')
full=io.open(r'D:\cann2026\ref\research\_tbl7.md',encoding='utf-8').read().rstrip('\n')
alias=io.open(r'D:\cann2026\ref\research\_alias.md',encoding='utf-8').read().rstrip('\n')
t=t.replace('<!--TBL7-->',"### 7.3 四处 🔴 的逐 md5 行号（照这张表改代码）\n\n"+red+"\n\n### 7.4 全部 40 条签名 × 38 个 md5 的完整命中矩阵\n\n"+full)
t=t.replace('<!--ALIAS-->',alias)
old="**位置**：`D:\\cann2026\\work\\w646\\pkgB1\\op_kernel\\linalg_eigh.cpp`，md5 `b86cd8eb`，**6519 行**，**L5659-L5660**（函数 `M1DSturmCountQ`，L5653 起）。其余 md5 行号见 §7 列 `S1`/`S3` 邻列（`S3` 右侧的 `S10` 之后；本签名在 §7 表里对应列 `S3` 同段，精确值：`30ebe06a` 6463 行 → L5603/L5604，`8e65b153` 6553 行 → L5707/L5708）。`[实测]`"
new="**位置**：`D:\\cann2026\\work\\w646\\pkgB1\\op_kernel\\linalg_eigh.cpp`，md5 `b86cd8eb`，**6519 行**，**L5659-L5660**（函数 `M1DSturmCountQ`，L5653 起）。其余 37 个 md5 的对应行号一律查 **§7.3 表 R1 列**（已按 md5 逐一机械解析，未手算）：6463 行族 → L5603/L5604，6553 行族 → L5693/L5694，6558 行族 → L5698/L5699，7773 行 → L6743/L6744。`[实测]`"
assert old in t
t=t.replace(old,new)
io.open(doc,'w',encoding='utf-8',newline='\n').write(t)
raw=open(doc,'rb').read()
print('bytes',len(raw),'BOM',raw[:3]==b'\xef\xbb\xbf','lines',raw.count(b'\n'))
print('placeholder left:', t.count('<!--'))