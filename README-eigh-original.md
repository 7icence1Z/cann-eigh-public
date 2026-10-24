# cann-eigh

> ## ⚠ 这是**最初的仓库说明**，只作历史留档，不要按它操作
>
> 现状（2026-10-25）：
> - 提交面 = **`eigh/variants/w232-FINAL-8of12/`**（5 个文件，平台 8/12），不是仓库根的 `op_host/`+`op_kernel/`。
> - 判分判据原文见 `docs/题目原文-eigh-实对称特征分解.md`；
>   唯一权威现状见 `docs/W231-现状总览与路线判决-20261025.md`；
>   文档该信哪份见 `docs/README-索引.md`。
> - 平台**逐元素、带符号**比较特征向量（不归一化列符号）。

华为 CANN / 昇腾算子竞赛 —— **eigh**（对称矩阵特征值分解）AscendC 算子实现。

> 私有团队仓库。提交面 = 本仓库 `op_host/` + `op_kernel/` 下的 4 份源码。

## 提交文件（4 份源码文本）
- `op_kernel/linalg_eigh_tiling.h`
- `op_kernel/tiling_key_linalg_eigh.h`
- `op_host/linalg_eigh.cpp`
- `op_kernel/linalg_eigh.cpp`

## 竞赛官方链接
| 用途 | 链接 |
|---|---|
| 官网/登录 | https://cannjudge.cn |
| 报名 | https://competition.gitcode.com/competition/2097551679805423618 |
| 题目页 | https://cannjudge.cn/public/2026_electronic/eigh |
| 提交页 | https://cannjudge.cn/public/2026_electronic/eigh/submit |
| 题目包(ZIP, 免登录) | https://cannjudge.cn/api/problems/6ab0ff0ab0477ec41e34ea53/package |
| 模板 | https://cannjudge.cn/api/problems/6ab0ff0ab0477ec41e34ea53/template |

## 平台端点（实测）
公开：`GET /api/problems/{id}` · `/name/{name}?contestId=` · `/{id}/template` · `/{id}/package` · `/{id}/ranking?page=&size=` · `/api/groups/public` · `/api/contests/group/{gid}` · `/api/users/captcha`
需登录：`POST /api/users/login` · `POST /api/submissions/submit` · `GET /api/submissions/{sid}`

## 算法要点
- 一维 Jacobi 旋转 + MGS 重正交 + Rayleigh 商精化 + 升序排序
- 分核维度 = batch；纯 AIV；UB 全驻（n≤128）
- 提交形态：`POST /api/submissions/submit`，报文含上述 4 份源码字符串

## 构建
```bash
# host 语法门（实测 RC=0）
g++ -fsyntax-only -std=c++17 -I$ASCEND/x86_64-linux/include -I$ASCEND/include \
    -I$ASCEND/x86_64-linux/include/ascendc/host_api op_host/linalg_eigh.cpp
```
