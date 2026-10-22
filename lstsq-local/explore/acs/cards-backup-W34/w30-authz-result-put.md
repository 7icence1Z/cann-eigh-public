# 探索卡 · w30-authz-result-put

## ① 结构化事实段（≤500 字）

```yaml
node_id: w30-authz-result-put
parent: lstsq:w30-authz-testcases-bypass
domain: explore
verdict: CONFIRMED
结论: `PUT /api/submissions/{sid}/result`（判题器回写成绩的回调端点）**缺少权限检查**：未登录 401，但任何普通登录用户返回 400「invalid params」而非 403。OPTIONS 同端点返回 Allow: PUT。对照：`PUT /api/judge-machines/heartbeat` 403 仅管理员、`PUT /api/problems/{id}` 403 permission denied ⇒ 鉴权模型不一致，只有 result 端点漏检。若构造合法 body（result[] 的 precision_ratio/time/testcase_status）即可改写提交成绩。**未利用**（篡改竞赛成绩属违规/违法，超出逆向授权）。已撰可复现文档（桌面）。
证据指针:
  - /tmp/w29/align/PENTEST-ROUND2.md
  - 桌面/cannjudge-改分漏洞报告-20261021.md
exit_ref: VP-667
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信（info_gain=high）—— 唯一确证鉴权缺陷；作为漏洞报告素材，不作为提分手段。
```
