import io
p="hostprobe.cpp"
s=io.open(p,encoding="utf-8",newline="").read()
old='''            std::fprintf(stderr, "\\n");
        }'''
new='''            // 末尾连续 0 的起点 + 全缓冲最后一个非 0 元素
            {
                const int64_t tot = (m.registered + m.slack) / 4;
                int64_t lastNz = -1;
                for (int64_t k = tot - 1; k >= 0; --k)
                    if (b2[k] != 0.0f) { lastNz = k; break; }
                int64_t zStart = tot;
                for (int64_t k = tot - 1; k >= 0; --k) {
                    if (b2[k] != 0.0f) break;
                    zStart = k;
                }
                std::fprintf(stderr, "[UBPROBE][zeros] ord=%d lastNonZeroIdx=%lld zeroRunStart=%lld"
                                     " zeroRunLen=%lld\\n",
                             m.order, (long long)lastNz, (long long)zStart, (long long)(tot - zStart));
            }
            std::fprintf(stderr, "\\n");
        }'''
assert old in s
s=s.replace(old,new,1)
io.open(p,"w",encoding="utf-8",newline="").write(s)
print("ok")
