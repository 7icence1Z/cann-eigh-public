# 方向② 复现实验（探针）

## 文件
- `subblock_probe.cpp` / `subblock_main.cpp` — 观测 CPU 仿真桩的执行体模型（进程数、GetBlockIdx/GetBlockNum/GetSubBlockNum/GetTaskRation 取值）
- `subblock_results.txt` — 实测输出
- `collision_demo.cpp` / `collision_main.cpp` — 复现 A2 的 workspace 切片索引方式，检测「同片被多执行体写」与「切片越界」
- `collision_results.txt` — 实测输出
- `build/` — 编译产物

## 复现命令
见 `../命令记录.md`。
