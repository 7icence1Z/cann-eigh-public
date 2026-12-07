# 题目契约实测（公开只读 API）· 修正「提交形态」判据

> 执行体：Reasonix（主 Agent）· 2026-10-10 · 全部数据来自 `cannjudge.cn` 公开只读接口，**未使用任何需登录能力**

## 1. 结论先行（两条，都推翻/修正了上游推断）

1. **`code_template = "custom_template"`，且本赛事 10 题全部相同** → 该字段**不能用于"二分流"**。
   `docs/调研-AscendC工程范式.md` §2.0 关于"以 `problem.code_template` 分流 `npu_kernel_dev` vs 传统算子工程"的判据，**在本赛事不适用**（那是 CANNJudge 其他赛道/其他赛事的取值）。
2. **eigh 的实际工程文件树，公开面拿不到** —— 唯一途径是 `cannjudge_cli.py download`（需登录）。
   `custom_template` 的语义＝"平台为每道题下发一份自定义工程模板"，模板内容随题目包走。

## 2. 实测数据

### 2.1 十题的 `code_template` 一览（2026-10-10 实抓）

| 题 | problem_id | code_template | difficulty | score_mode | testcases |
|---|---|---|---|---|---|
| swiglu | 6ab0f890b0477ec41e3146a7 | custom_template | 2 | 1 | 9 |
| treeline | 6ab0f969b0477ec41e31c112 | custom_template | 4 | 1 | 17 |
| firecand | 6ab0fb08b0477ec41e32a670 | custom_template | 2 | 1 | 12 |
| safetybelt | 6ab0fd36b0477ec41e33e401 | custom_template | 2 | 1 | 12 |
| splineconv | 6ab0fdcab0477ec41e342fc6 | custom_template | 4 | 1 | 12 |
| **eigh** | **6ab0ff0ab0477ec41e34ea53** | **custom_template** | 4 | 1 | **12** |
| det | 6ab0fe98b0477ec41e34a06e | custom_template | 4 | 1 | 12 |
| lstsq | 6ab0ff69b0477ec41e3515bc | custom_template | 4 | 1 | 12 |
| pinv | 6ab10035b0477ec41e358e1a | custom_template | 4 | 1 | 12 |
| solve | 6ab10091b0477ec41e35b5cc | custom_template | 4 | 1 | 12 |

### 2.2 eigh 题目对象全部字段（公开 API 返回，逐字段实录）

```
_id=6ab0ff0ab0477ec41e34ea53   ID=2138   contest_id=6aa3bb4f2d3dd2c5aeab7eef
name/canonical_name=eigh       title=实对称矩阵谱分解算子 eigh
version_no=1  version_label=v1   version_root_id=6ab0ff0ab0477ec41e34ea53
code_template=custom_template  cann_version=9.0.0
score_mode=1   use_baseline=False   iterations=5   difficulty=4
ranking_submission_mode=latest     tags=[]（空）
testcases=[12 条]  ← 每条**只暴露** {_id, type=default, baseline=None, ID}
theory_*（理论答题，本题未启用：questions=[]、selection_rules=[]、show_answer=False）
__v=1
```

**关键局限**：`testcases[]` **不含 shape / dtype / 用例名 / 耗时基线**，只有 id。
→ 想拿 testcase 的输入 shape 分布（对分档 tiling 很关键），也必须走 `download` 或赛后平台数据。

### 2.3 题面（`desc`）与本地档案一致性
公开 API 的 `desc` 全文与 `P0b-调研/_原始材料`、`目标卡-v1` 记录**逐条一致**（UPLO 补全公式、n∈[1,512]、batch∈[1,64]、λ 非降序、Q 按列存、`atol/rtol ≤1e-4`、正交性/重构判据、三条禁止事项、`output=Q diag(λ) Qᵀ`）。
→ 题面无需再核；**唯一未知量是工程模板与用例 shape**。

### 2.4 附带确认的平台事实
- eigh 的 12 个 testcase 与 README 记录一致（不是 9 个）；swiglu 是 9 个（与该题难度 2 相符）
- `score_mode=1`、`use_baseline=False`、`iterations=5`、`ranking_submission_mode=latest` 与档案一致

## 3. 下一步：**题目包无需登录，已直接获取**（本节已更新）

**平台页面路由**（从 `app.js` 路由表实读，非推测）：
```
/public/:contestName/:problemName            → https://cannjudge.cn/public/2026_electronic/eigh
/public/:contestName/:problemName/ranking    → .../eigh/ranking
/public/:contestName/:problemName/submit     → .../eigh/submit
```
（三个 URL 实测均 HTTP 200。）

**题目模板包（无需登录）**：
```bash
curl -sL -o eigh-template.zip \
  "https://cannjudge.cn/api/problems/6ab0ff0ab0477ec41e34ea53/package"
# → HTTP 200, application/zip, LinalgEigh_problem_2138_template.zip
unzip -o eigh-template.zip -d official-template
```
→ 真实文件树与接口契约见 `题目模板-官方原件解析.md`（**交付形态的不确定性已消除**）。

**仍需登录才能做的**（仅"提交/查询成绩"）：
```bash
pip install requests
bash <skill>/login.sh --account '<你的邮箱或手机号>'    # ★必须交互 TTY，由本人输入密码
python3 cannjudge_cli.py submit --problem-id 6ab0ff0ab0477ec41e34ea53 \
        --project-dir ./official-template --dry-run     # 干跑，不发源码
```
> 登录凭据 = **cannjudge 平台账号（邮箱/手机号）+ 密码**；平台**不保存密码**，会话只存 userId/Cookie（`~/.cannjudge/session.json`，POSIX 600）。
> **Windows 上的会话不能复制到 Linux 用** —— 本机是 WSL，需在 WSL 内登录。

**账号纪律（沿用既定红线）**：
- 全程只用**绑定了 GitCode 的那个账号**（本档案中记为账号 B，GitCode 用户名 `U-Illll`）
- **暂停一切绑定/解绑操作**
- 会话文件 `~/.cannjudge/session.json`：Windows 走 DPAPI、POSIX 权限 600，**最长 7 天**；**Windows 上的会话不能复制到 Linux 用**——本机（WSL/Linux）需重新 login

**本机现状**：`~/.cannjudge/` 不存在、本机无 `cannjudge_cli.py` → **从未在本机登录过**（此前所有侦察均走公开只读接口）。

## 4. 对已有交付物的影响

| 交付物 | 影响 |
|---|---|
| `docs/调研-AscendC工程范式.md` §2.0 | ⚠️ 分流判据在本赛事不适用；`npu_kernel_dev` 的**约束条文**（不得加 `main()`/include guard/`#pragma once`）在本赛事是否生效**待下载后确认** |
| `src/**` 骨架 | 不变（传统工程形态仍是合理的本地开发形态）；但**提交形态**要等 `download` 后再裁剪 |
| `docs/集成-接口与目录契约.md` §1 | 接口契约不受影响（题面已双源核验一致） |
