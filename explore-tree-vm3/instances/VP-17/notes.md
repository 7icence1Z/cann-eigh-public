VP-17 验证：submission_id 路由回填。
运行仓库根目录的确定性脚本，使用隔离 jsonl sink，6 个实例各生成 2 条记录。
复现命令：`cd /home/wzh/go/verimode3 && python3 tools/vp/vp17_sid_routing.py --out /tmp/vm3-VP-17/routing.json`
结果：12/12 条已回填唯一 sid，sid → (vp, instance) 一致，孤儿 sid 为 0；机器判据全部 true。
原始控制台摘要见 `evidence/run.log`，结构化记录摘要见 `evidence/routing.json`。
注意：从实例目录直接执行相对路径会找不到脚本；需在仓库根目录运行。未调用平台提交接口。
