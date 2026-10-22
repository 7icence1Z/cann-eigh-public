## VP-11 临时文件命名隔离
- 命令：`cd /home/wzh/go/verimode3 && python3 tools/vp/vp11_tmp_isolation.py --instances 6 --files 50 --out /tmp/vm3-VP-11/tmp-audit.json`
- 测试并发写 6 组、每组 50 个文件；总计 300 文件、300 个不同 uuid。
- 归属不匹配 0，重复 uuid 0，索引冲突 0；脚本清理后残留 0，judge 全 true，判定 PASS。
- 原始 JSON：`evidence/tmp-audit.json`；运行器原路径：`/tmp/vm3-VP-11/tmp-audit.json`。
- 复现前提：工作树包含 `tools/vp/vp11_tmp_isolation.py` 且 `/tmp` 可写；脚本会先清理 `/tmp/vm3-VP-11/run`。
