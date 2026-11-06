# w476-v2-scalardot — V2N 记录包（**不要从这里出货**）

出货目录只有一个：`../w476-smallaline`（当前 `d60ebcaf…` = 按 n 分派版）。
本目录停在真机跑过的那一版，留作记录：

- `linalg_eigh.cpp` md5 **`cde3b27458de101ab38e19f8e850a79e`**（335079 B），真机提交号 `6ae34651`：
  12/12 Pass、**score 39.42（榜第 3）**，n=50 `precision_ratio` 回到 1.0（tc05 656.66 µs），
  代价是小 n 掉了 5.5 µs（tc01 85.80 / tc04 81.88，bar 81.7 / 74.2）。
- 内容 = 基线 `6b0ab79c`（真机 12/12）+ V2（QL 裸 sqrt、三对角化两处 `ReduceSum`→标量点积）
  + V2N（QL 里无条件补一次 **rsqrt 型**牛顿）。
- 重建：`py -3 work\w476\mk_fromdev.py v2n`（只写本目录，回读校验 md5）。
- 更早的 `3ade98d1…`（V2，真机 n=50 `precision_ratio=0.996`、小 n 反而更快）已作废。
- 为什么小 n 要拆回去、为什么大 n 不能拆：见 `../w476-smallaline/NOTE.md` 与 `work\w476\REPORT.md` §0d。
