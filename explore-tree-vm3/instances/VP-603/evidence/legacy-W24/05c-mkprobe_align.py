p = "/tmp/vm3-VP-603-probe/code/op_kernel/linalg_lstsq.cpp"
s = open(p, encoding="utf-8").read()
anchor = "            for (uint32_t i = 0; i < mA; ++i) { ubV.SetValue(i, 0.0f); }\n"
assert s.count(anchor) == 1
probe = anchor + """            // VP-603 对齐探针（仅 /tmp 副本，不进正式变体）
            if (b == 0u && j == 0u) {
                const uint64_t aC = (uint64_t)ubC.GetPhyAddr();
                const uint64_t aV = (uint64_t)ubV.GetPhyAddr();
                AscendC::PRINTF("ALIGN ubC_addr=%d ubC_off32=%d ubV_addr=%d ubV_off32=%d mA=%d axpy_bytes=%d\\n",
                                (int32_t)(uint32_t)(aC & 0x7fffffffu), (int32_t)(aC % 32u),
                                (int32_t)(uint32_t)(aV & 0x7fffffffu), (int32_t)(aV % 32u),
                                (int32_t)mA, (int32_t)(mA * (uint32_t)sizeof(float)));
            }
"""
s = s.replace(anchor, probe)
open(p, "w", encoding="utf-8").write(s)
print("probe inserted")
