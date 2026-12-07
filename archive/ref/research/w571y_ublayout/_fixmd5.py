import io,re
src = io.open(r"D:\cann2026\ref\research\w571y_hostsim\host571y.cpp", encoding="utf-8", errors="replace").read()
i = src.index("namespace hs_md5 {")
j = src.index("}  // namespace hs_md5") + len("}  // namespace hs_md5")
good = src[i:j]
p = r"D:\cann2026\ref\research\w571y_ublayout\hostprobe.cpp"
s = io.open(p, encoding="utf-8", newline="").read()
a = s.index("namespace hs_md5 {")
b = s.index("}  // namespace hs_md5") + len("}  // namespace hs_md5")
s = s[:a] + good + s[b:]
io.open(p, "w", encoding="utf-8", newline="").write(s)
print("md5 block replaced:", len(good))
