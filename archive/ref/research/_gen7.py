import json,io,collections
j=json.load(open(r'D:\cann2026\ref\research\_sites_all.json',encoding='utf-8-sig'))
order=["S3_sturmdiv","S4_sturmmask","S5_sturmmaxs","S5b_sturmmins","S6_sturmscale",
       "S10_tkz","S2_r0","S1_xnz0","S14_lNmax","S15_dadiv","S16_ddhizero","S17_dfqhizero",
       "S18_leadzero","S21_dlartg","S19_tfsqrt0","S20_dfsqrt0","S7_cnorm","S22_ternaryinv",
       "S23_ternary5","S8_tailnorm","S9_normz","S11_gap","S35_clus3","S24_wguard","S25_wdguard",
       "S12_dsort","S13_lamsort","S27_oknopass","S30_sturmok1","S31_lohi","S32_wG","S29_ordcheck",
       "S26_normsq","S28_betaz","S33_xnorm","S34_fastit","S36_qldefl","S39_sturmq","S40_sturmcnt"]
short={"S3_sturmdiv":"S3","S4_sturmmask":"S4","S5_sturmmaxs":"S5a","S5b_sturmmins":"S5b",
 "S6_sturmscale":"S6","S10_tkz":"S10","S2_r0":"S2","S1_xnz0":"S1","S14_lNmax":"S14","S15_dadiv":"S15",
 "S16_ddhizero":"S16","S17_dfqhizero":"S17","S18_leadzero":"S18","S21_dlartg":"S21","S19_tfsqrt0":"S19",
 "S20_dfsqrt0":"S20","S7_cnorm":"S7","S22_ternaryinv":"S22","S23_ternary5":"S23","S8_tailnorm":"S8",
 "S9_normz":"S9","S11_gap":"S11","S35_clus3":"S35","S24_wguard":"S24","S25_wdguard":"S25",
 "S12_dsort":"S12","S13_lamsort":"S13","S27_oknopass":"S27","S30_sturmok1":"S30","S31_lohi":"S31",
 "S32_wG":"S32","S29_ordcheck":"S29","S26_normsq":"S26","S28_betaz":"S28","S33_xnorm":"S33",
 "S34_fastit":"S34","S36_qldefl":"S36","S39_sturmq":"S39","S40_sturmcnt":"S40"}
rows=[]; aliases=collections.defaultdict(list)
for path,rec in j.items():
    if 'op_host' in path: continue
    aliases[rec["md5"]].append(path.replace('D:\\cann2026\\',''))
    rows.append(rec)
seen=set(); uniq=[]
for r in sorted(rows,key=lambda r:r["md5"]):
    if r["md5"] in seen: continue
    seen.add(r["md5"]); uniq.append(r)
def cell(r,s):
    v=r["sites"].get(s)
    return ",".join(str(x) for x in v) if v else "—"
# 7.3 compact red table
c=["| md5(8) | 总行数 | R1 `q` 判据 (S39/S40) | R2 Sturm 掩码 (S3/S4/S5a/S5b/S6) | R3 旋转 (S2) | R4 反射子 (S10) |","|---|---|---|---|---|---|"]
for r in uniq:
    r2=" / ".join([cell(r,"S3_sturmdiv"),cell(r,"S4_sturmmask"),cell(r,"S5_sturmmaxs"),cell(r,"S5b_sturmmins"),cell(r,"S6_sturmscale")])
    c.append("| `%s` | %d | %s / %s | %s | %s | %s |"%(r["md5"],r["lines"],cell(r,"S39_sturmq"),cell(r,"S40_sturmcnt"),r2,cell(r,"S2_r0"),cell(r,"S10_tkz")))
io.open(r'D:\cann2026\ref\research\_tbl_red.md','w',encoding='utf-8',newline='\n').write("\n".join(c)+"\n")
# full table
lines=["| md5(8) | 总行数 | " + " | ".join(short[s] for s in order) + " |","|---|---|" + "---|"*len(order)]
for r in uniq:
    lines.append("| `%s` | %d | %s |" % (r["md5"], r["lines"], " | ".join(cell(r,s) for s in order)))
io.open(r'D:\cann2026\ref\research\_tbl7.md','w',encoding='utf-8',newline='\n').write("\n".join(lines)+"\n")
al=[]
for md5,paths in sorted(aliases.items()):
    n=[r for r in uniq if r["md5"]==md5][0]["lines"]
    al.append("- `%s`（%d 行）× %d 份：%s" % (md5, n, len(paths), "；".join(sorted(paths))))
io.open(r'D:\cann2026\ref\research\_alias.md','w',encoding='utf-8',newline='\n').write("\n".join(al)+"\n")
print("ok", len(uniq))