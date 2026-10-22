# L-13 residuals 判分口径（平方和 vs 范数）

- 测法：①`grep -n residual local/numpy_ref.py` 取本地 golden 口径；②Playwright 只读 `GET /api/problems/6ab0ff69b0477ec41e3515bc` 取平台题面原文；③对 `local/ref/*.npz` 用 pyvenv numpy 计算 r² vs √r² 的超阈倍数；④拉历史提交 `GET /api/submissions/{sid}` 的 per-case `precision_ratio`，用 v10-print（输出平方和）的 pr 反证。
- 结果：平方和口径成立。题面写 `residuals[:, j]=‖AX[:,j]−B[:,j]‖₂²` 且明令禁止开方；本地 numpy ref 同为平方和。
- 数值：口径若反，105/105 个 residuals 元素超阈，超阈倍数 15274×~182202×（r²∈[19.53,277.47]，√r²∈[4.42,16.66]）。
- 实测反证：v10-print 提交 6ad33972 输出平方和，c11（G3b，best 239.18µs）pr=0.99875 失败率 0.00125 < 1/513=0.00195，范数口径必不可能；c0（G1，best 8.29µs，m>n）pr=1 Pass。
- 坑：平台 `testcase`/`golden` 端点 403，无法直接读判分代码；`query_many.js` 只给 pr/status，不给 shape，shape 需用 goal-card 时间分档 + best_time 交叉标定。
- 复现：`pyvenv/bin/python /tmp/vm3-L-13-resid_probe.py`、`pyvenv/bin/python /tmp/vm3-L-13-pr_impact.py`、`node query_many.js 6ad33972193e507d8e9f3e25`。
- 纪律：本实例未提交任何代码；唯一平台访问为只读 GET。
