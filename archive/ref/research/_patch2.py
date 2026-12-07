import io
doc=r'D:\cann2026\ref\research\W571y_SELFIMMOLATE_PREDICATE_SWEEP.md'
t=io.open(doc,encoding='utf-8').read()
reps=[
("（共 **45 个 kernel 文件 / 38 个唯一 md5**）+ 3 个 `op_host` 文件。",
 "（共 **45 个 kernel 文件 / 38 个唯一 md5**）+ **33 个 `op_host` 文件 / 3 个唯一 md5**。"),
("- `op_host` 文件 **3 个**唯一 md5：`b0339982`（221 行，pkgB1）、`bf7533e9`（231 行，pkgD1）、`f214f29d`（236 行，pkgD2）`[实测]`。",
 "- `op_host` 文件 **33 份**、**3 个唯一 md5**：`b0339982`（221 行，×26 份）、`bf7533e9`（231 行，×1）、`f214f29d`（236 行，×6）`[实测]`。"),
("- **`op_host` 侧 0 处**：三个 host 文件（221/231/236 行）里没有任何以浮点计算结果为判据的分支，纯 tiling 整数运算 `[实测]`。",
 "- **`op_host` 侧 0 处**：33 份 host 文件（221/231/236 行，3 个 md5）里没有任何以浮点计算结果为判据的分支，`sqrt`/浮点除法/浮点比较命中数为 **0**（唯一命中是 `std::memset`），纯 tiling 整数运算 `[实测]`。"),
("| `op_host` 3 个文件（`b0339982`/221、`bf7533e9`/231、`f214f29d`/236） | — | **0 处浮点判据**：全文无 `sqrt`、无浮点除法参与分支，纯 tiling 整数算术 `[实测]` |",
 "| `op_host` 33 份 / 3 个 md5（`b0339982`/221×26、`bf7533e9`/231×1、`f214f29d`/236×6） | — | **0 处浮点判据**：`sqrt` 命中 0、浮点除法命中 0、浮点比较命中 0，纯 tiling 整数算术 `[实测]` |"),
]
for a,b in reps:
    assert a in t, a[:40]
    t=t.replace(a,b)
io.open(doc,'w',encoding='utf-8',newline='\n').write(t)
raw=open(doc,'rb').read()
print('BOM',raw[:3]==b'\xef\xbb\xbf','lines',raw.count(b'\n'),'bytes',len(raw))