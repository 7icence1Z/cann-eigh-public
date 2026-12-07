import io
p="hostprobe.cpp"
s=io.open(p,encoding="utf-8",newline="").read()
old='''                 sumField(6), sumField(7), sumField(8), sumField(9), sumField(10));'''
new='''                 sumField(6), sumField(7), sumField(8), sumField(9), sumField(10));
    std::fprintf(stderr, "[UBPROBE] PROBE");
    for (int k = 0; k < 16; ++k) std::fprintf(stderr, " p%d=%lld", k, AscendC::HsProbeGet(k));
    std::fprintf(stderr, "\\n");'''
assert old in s
s=s.replace(old,new,1)
io.open(p,"w",encoding="utf-8",newline="").write(s)
print("ok")
