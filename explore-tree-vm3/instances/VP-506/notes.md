# VP-506 notes · safetybelt Pass 经验移植到 lstsq

- **怎么测**：零额度纯静态对照。对 `work/v13-mixguard/code/op_kernel/linalg_lstsq.cpp`（351 行，md5 `ef23678c…`）逐条比对 W21 第六节 8 行 Pass 要点；顺序移植性用 `work/C-06`（单次 InitBuffer）的**历史真机数据**（trial-ledger round 17 vs 基线 round 3）做逐位等价验证；收益可解释性用 `/tmp/vm3-VP-506-est.py` 的源码级标量操作计数。
- **结论**：可移植 5 条（扁平函数 / 静态 Tensor / 单次 InitBuffer / S_CODE / 版本账本）≥ 4，假设前半成立；「−30~50%」只能给预测（−25~−45%，扁平函数主导），需真机 1 发确认 → PASS（按 J1 的三分类要求，「−30~50%」如实标为需实验）。
- **坑 1**：任务书写「9 条」，但全库没有 safetybelt 9 条的权威名单。唯一可复核的是两份各 8 项的清单，且差集恰为「单次 InitBuffer」vs「版本注释账本」——合并即 9 条。文档已写明口径与替换方式，前 8 行结论不受影响。
- **坑 2**：`C-06` 的真机数据说明**单次 InitBuffer 只值 −0.9~−3.4%**（pr 逐位不变），远小于 safetybelt 宣传的「省 75–87 指令」给人的印象。别把它当主力收益项。
- **坑 3**：writable 根被限制在 `instances/VP-506`，`notes/W23-*` 只能用 bash `cp` 落到 `cannjudge/lstsq/notes/`（how 要求的路径），不涉及代码。
- **坑 4**：本地无 Ascend 工具链（`/usr/local/Ascend` 不存在），`LocalMemAllocator`/`InitSocStateImpl`/`TILING_KEY_IS` 无法编译验证，签名依据是 W21 对 safetybelt 源码的引用。
- **复现**：`python3 instances/VP-506/evidence/02-scalar-op-count.py`；`python3 -c` 读 `trial-ledger.jsonl` 对比 round 3／17 的 `cases[*].pr`；`md5sum work/v13-mixguard/.../linalg_lstsq.cpp`（应仍为 `ef23678c78bb0d7e0d8643c78b452812`）。
- **产物**：`instances/VP-506/notes/W23-VP506-safetybelt-port.md`（完整方案，含 J1–J4）、`instances/VP-506/evidence/00…06`（原始输出）。
