import io
p="hostprobe.cpp"
s=io.open(p,encoding="utf-8",newline="").read()
old='''    std::fprintf(stderr, "\\n");
}'''
new='''    std::fprintf(stderr, "\\n");
    if (!AscendC::HsFnTable().empty()) {
        std::fprintf(stderr, "[UBPROBE] FNS fired=%d\\n", (int)AscendC::HsFnTable().size());
        for (size_t i = 0; i < AscendC::HsFnTable().size(); ++i)
            std::fprintf(stderr, "[UBPROBE] FN %s %lld\\n", AscendC::HsFnTable()[i].name,
                         AscendC::HsFnTable()[i].cnt);
    }
}'''
assert old in s
s=s.replace(old,new,1)
io.open(p,"w",encoding="utf-8",newline="").write(s)
print("ok")
