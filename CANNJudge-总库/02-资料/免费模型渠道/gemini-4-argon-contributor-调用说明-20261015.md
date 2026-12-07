# `gemini-4-argon-contributor` 调用说明（给其他会话 / agent）

> **性质**：本机实测打通版（2026-10-15），所有代码片段均已实跑验证。
> **一句话**：这个模型**不支持 OpenAI 兼容协议**，必须用 **Google 原生 `generateContent`** 协议调用。用错协议一律 `400 ModelProtocolUnsupported`。

---

## 0. 先跑这条自证（30 秒）

```bash
source ~/go/opencode-keys.env        # 内含 export OPENCODE_GO_API_KEY=...
SID="sess-$(date +%s)"
curl -s -X POST \
  "https://opencode.ai/inference/go/v1/models/gemini-4-argon-contributor:generateContent" \
  -H "Authorization: Bearer $OPENCODE_GO_API_KEY" \
  -H "content-type: application/json" \
  -H "x-opencode-session: $SID" \
  -d '{"contents":[{"role":"user","parts":[{"text":"Reply exactly: OK"}]}],"generationConfig":{"maxOutputTokens":32}}'
```
预期：`{"responseId":"...","candidates":[{"finishReason":"STOP",...,"parts":[{"text":"OK",...}]}],...}`

---

## 1. 硬事实（五条，少一条就失败）

| # | 项 | 值 |
|---|---|---|
| 1 | **端点** | `POST https://opencode.ai/inference/go/v1/models/gemini-4-argon-contributor:generateContent` |
| 2 | **协议** | **Google 原生**（`@ai-sdk/google`）。**不是** `/v1/chat/completions`、**不是** `/v1/messages`、**不是** `/v1/responses` |
| 3 | **认证** | `Authorization: Bearer $OPENCODE_GO_API_KEY`（`~/.cache/opencode` 无关；key 在 `~/go/opencode-keys.env`，**注意该文件用 `export ` 前缀**）|
| 4 | **必带 header** | `x-opencode-session: <任意稳定字符串>` —— **缺了直接 `400 MissingSessionID`**，不是可选优化 |
| 5 | **前置开关** | workspace `Privacy` → *"Allow paid endpoints that train on request data"* 必须开启，否则 `400 ... trains on request data` |

> ⚠️ 注意 base 是 **`/inference/go/v1`**，不是 `/zen/go/v1`。两个 base 的 `/models` 列表相同，但 **gemini 的模型专用路径只在 `inference` base 上存在**（`/zen/go/v1/models/...` 返回 HTML 404）。
> ⚠️ **没有 OpenAI 兼容端点。** 不要用 OpenAI SDK / LangChain 的 `ChatOpenAI` / 任何假设 `chat/completions` 的封装去连它 —— 会 400。

---

## 2. 请求格式（Google 原生）

```jsonc
{
  "contents": [
    {"role": "user",  "parts": [{"text": "你好"}]},
    {"role": "model", "parts": [{"text": "你好，有什么可以帮你？"}]},   // 多轮历史
    {"role": "user",  "parts": [{"text": "继续"}]}
  ],
  "systemInstruction": {"parts": [{"text": "You are terse."}]},        // 可选：系统提示
  "generationConfig": {"maxOutputTokens": 4096}                        // 输出上限 ≤ 65536
}
```

- 角色只有 `user` / `model`（**没有 `assistant`**）
- 多轮：把历史按顺序放进 `contents`
- system prompt 用 **`systemInstruction`**（不是 messages 里的 system role）

## 3. 返回解析

```jsonc
{
  "candidates": [{
    "finishReason": "STOP",
    "content": {"role": "model", "parts": [{"text": "...", "thoughtSignature": "..."}]}
  }],
  "usageMetadata": {"promptTokenCount": 38, "candidatesTokenCount": 8, "thoughtsTokenCount": 0, "totalTokenCount": 46}
}
```
取文本：`candidates[0].content.parts[*].text` 拼接（一个响应可能多 part）。
- `thoughtSignature`：**不要丢**，tool 闭环要原样回传（见 §4）。
- usage 在 **`usageMetadata`**（不是 `usage`）。
- `thoughtsTokenCount` > 0 表示有内部推理（reasoning）。

## 4. Tool calling（含必踩的坑）

**声明工具**（同请求加 `tools`）：
```jsonc
"tools": [{"functionDeclarations": [{
  "name": "get_weather", "description": "Get weather",
  "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
}]}]
```

**模型返回**（注意 `finishMessage`）：
```jsonc
{"finishReason":"STOP","finishMessage":"Model generated function call(s).",
 "content":{"parts":[{"thoughtSignature":"ElkK...==","functionCall":{"id":"call_114042","name":"get_weather","args":{"city":"Shenzhen"}}}]}}
```

**回传结果** ⚠️ **关键坑**：回传的 `model` part 必须**原样带上整个 part**（含 `thoughtSignature` 与 `id`）。手写省略 `thoughtSignature` 会报：
```
400 Function call is missing a thought_signature in functionCall parts.
```
正确姿势（**实测闭环通过**）：
```jsonc
"contents": [
  {"role": "user",  "parts": [{"text": "What's the weather in Shenzhen?"}]},
  {"role": "model", "parts": [ <把上一轮返回的那个 part 整对象原样放回> ]},
  {"role": "user",  "parts": [{"functionResponse": {"name": "get_weather",
                                "response": {"temperature": "28C", "condition": "sunny"}}}]}
]
```
→ 得到最终文本："The weather in Shenzhen is sunny with a temperature of 28°C." ✅

## 5. 流式

把 `:generateContent` 换成 **`:streamGenerateContent?alt=sse`**，返回 `data: {...}` SSE 行（实测可用）。

---

## 6. 错误对照表（照着查）

| 报错 | 原因 | 修法 |
|---|---|---|
| `400 ModelProtocolUnsupported` | 用了 chat/completions / messages / responses | 改 Google 原生 `:generateContent` |
| `400 MissingSessionID` | 缺 `x-opencode-session` | 补上该 header |
| `400 ... trains on request data` | workspace Privacy 开关没开 | 开 *"Allow paid endpoints that train on request data"* |
| `400 Function call is missing a thought_signature` | 回传 `functionCall` 时丢了 `thoughtSignature` | 原样回传整个 part |
| `403 RegionError: not available in your country` | 该模型有地区限制（本型号已通；同池 `muse-spark-*-contributor`、`cat-jam-free` 是此错）| 换出口或换模型 |
| `402 Insufficient account funds` | 走的是**付费池**（`/zen/v1`）| 本模型在 **Go 订阅内免费**，别误用付费池端点 |
| 返回 HTML | 路径不存在（base 写错，如 `/zen/go/v1/models/...`）| 用 `/inference/go/v1/models/<id>:generateContent` |

---

## 7. 现成工具（免手写协议）

```bash
bash ~/go/reasonix-scripts/gochat.sh gemini-4-argon-contributor "你的问题"
```
`gochat.sh` 已内置 `gemini-* → google 原生协议` 路由（2026-10-15 加入，备份 `gochat.sh.bak-20261015-gemini`）。
输出：assistant 文本到 stdout，`[finish]`/`[usage]` 到 stderr。

---

## 8. 模型规格与成本

| 项 | 值 |
|---|---|
| 上下文 | **1,048,576** tokens（1M）|
| 最大输出 | 65,536 tokens |
| 能力 | reasoning ✓ · tool_call ✓ · 输入支持 text/image/video/audio/pdf |
| 计费 | **Go 订阅内**（走订阅额度，无需额外余额）；官方单价 $2/$10 per 1M |
| 定价提醒 | 官方 **2026-12-01 起涨到 $4/$20** |

## 9. 纪律（重要）

- ⚠️ **数据会被用于训练**：官方文档明确该模型 *Model training: **Yes***、*Data retention: **Not ZDR***。**prompt 与补全会被用于训练 Google 模型**。
- 因此：**只发算子代码 / 公开资料**。**禁止**发厂商凭据、个人隐私、竞赛未公开资料、任何敏感原文。
- key 不落明文进对话/文档；只引用文件位置。

---

*来源：本机实测（协议探测 + 真实作答 + tool 闭环 + 流式）。报告：`低成本获取旗舰模型调研-20261015.md` §三·补*
