# J2 · 变体 diff 统计（相对当前提交基线 submit/code/op_kernel/linalg_eigh.cpp md5=936c99bc07bfcf0d9e929e7e260d529c）
diff 新增行: 42（含 +++ 头 1 行 ⇒ 实际新增 41 行）
diff 删除行: 1（含 --- 头 1 行 ⇒ 实际删除 0 行）
改动范围: 仅 M1DDsteqr（+2 辅助函数 M1DDlanstMaxV611/M1DDlasclV611、+4 缩放阈值常量、+正向缩放 11 行、+回缩放 8 行）
未改: EPS_F/EPS2F/SAFMIN/EPS2 常量、n>128 守卫、op_host/*、tiling.h

注：任务书『底=safe128』已过期（safe128 2911 行 vs submit/code 3208 行，914 行 diff，含 N200OPT n>128 GM 路径重写）；
    变体改以 submit/code（当前提交前沿，仿真基线同一文件）为底，保证归因唯一变量 = ISCALE。
