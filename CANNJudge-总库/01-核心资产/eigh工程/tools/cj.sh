#!/bin/bash
# cj.sh —— CANNJudge 轻量客户端（curl 封装，零依赖 jq）
#
# 设计要点（安全）：
#   * 密码**只从文件读**（--data-binary @file）→ 绝不进 shell history / ps aux
#   * cookie 存 ~/.cannjudge/cookies.txt（600）
#   * 提交报文用 python 组装（源码含换行/引号/中文，手写 JSON 会炸）
#
# 用法：
#   cj.sh setup                      # 建目录 + 生成凭据模板（你填密码）
#   （可用 CJ_HOME=/some/writable/path 覆盖会话目录）
#   cj.sh login                      # 登录，存 cookie，打印 userId
#   cj.sh whoami                     # 验证会话是否有效
#   cj.sh submit  [题目id] [工程目录]  # 提交（默认 eigh + ./proto）
#   cj.sh result  <submissionId>     # 查某次提交结果
#   cj.sh latest                     # 查我在该题下的最新提交
#   cj.sh rank    <题目id>            # 公开排行榜（无需登录）
#   cj.sh usecookie                   # ★ 用网页登录态（绕过密码）：见 usecookie 分支说明
set -uo pipefail
BASE=https://cannjudge.cn
# ⚠ 本机 $HOME 只读，只有 /home/wzh/go 可写 → 会话落在项目内（官方 CLI 默认的 ~/.cannjudge 会失败）
HOME_CJ="${CJ_HOME:-/home/wzh/go/cannjudge/eigh/.cannjudge}"
CRED="$HOME_CJ/login.json"; COOKIE="$HOME_CJ/cookies.txt"; USERJ="$HOME_CJ/user.json"
EIGH_ID=6ab0ff0ab0477ec41e34ea53
PY=/home/wzh/go/cannjudge/pyvenv/bin/python

cmd=${1:-help}; shift 2>/dev/null || true

case "$cmd" in
setup)
  mkdir -p "$HOME_CJ" && chmod 700 "$HOME_CJ"
  if [ -f "$CRED" ]; then echo "凭据文件已存在：$CRED（未覆盖）"; else
    cat > "$CRED" <<'JSON'
{
  "account": "在这里填你的邮箱或手机号",
  "loginType": "email",
  "password": "在这里填你的密码"
}
JSON
    chmod 600 "$CRED"
    echo "已生成模板：$CRED（权限 600）"
  fi
  echo
  echo "请编辑该文件，填好 account / loginType / password 后运行：  bash $0 login"
  echo "  loginType: 填邮箱用 \"email\"，填手机号用 \"phone\""
  ;;
login)
  [ -f "$CRED" ] || { echo "缺 $CRED，先跑: bash $0 setup"; exit 1; }
  chmod 600 "$CRED" 2>/dev/null
  # ★ 自动推断 loginType（与官方 cannjudge_cli.py 同规则：纯数字 6~15 位 → phone，否则 email）
  #   否则 account 填手机号而 loginType 仍是 "email" 时，服务端会报 invalid email
  "$PY" - "$CRED" <<'PYAUTO'
import json,sys,re
p=sys.argv[1]
d=json.load(open(p,encoding="utf-8"))
acc=str(d.get("account",""))
want="phone" if re.fullmatch(r"\d{6,15}", acc) else "email"
if d.get("loginType")!=want:
    d["loginType"]=want
    open(p,"w",encoding="utf-8").write(json.dumps(d,ensure_ascii=False,indent=2))
    print(f"[login] 自动修正 loginType -> {want}（account 形态：{'纯数字/手机号' if want=='phone' else '含@/邮箱'}）")
else:
    print(f"[login] loginType={want}（与 account 形态一致，无需修正）")
PYAUTO
  echo "[login] POST /api/users/login  （密码只从文件读，不进 ps/history）"
  code=$(curl -s -c "$COOKIE" -o "$USERJ" -w '%{http_code}' \
        -H 'Content-Type: application/json' --data-binary @"$CRED" \
        "$BASE/api/users/login")
  echo "[login] HTTP $code"
  chmod 600 "$COOKIE" "$USERJ" 2>/dev/null
  if [ "$code" = "200" ]; then
    echo "[login] 成功。userId ="; "$PY" -c "import json;d=json.load(open('$USERJ'));print('   ',d.get('_id'),d.get('nickname',''),'ID',d.get('ID'))"
  else
    echo "[login] 失败，响应："; head -c 500 "$USERJ"; echo
    echo "提示：若平台要求验证码，见脚本尾部注释的 captcha 流程"
  fi
  ;;
usecookie)
  # ★ 无密码通道：网页已用 GitCode/华为 OAuth 登录时，CLI 拿不到密码 —— 直接复用浏览器会话。
  #   用法（两种任一）：
  #     A) 把浏览器里 cannjudge.cn 的 Cookie 串存成文件：
  #          echo 'connect.sid=s%3A....' > $CJ/cookie.txt     # 名字/值照抄浏览器
  #     B) 或直接给环境变量： CJ_COOKIE='connect.sid=s%3A...' bash tools/cj.sh usecookie
  CKF="$HOME_CJ/cookie.txt"
  if [ -n "${CJ_COOKIE:-}" ]; then printf '%s\n' "$CJ_COOKIE" > "$CKF"; chmod 600 "$CKF"
  elif [ -f "$CKF" ]; then :
  else echo "缺 cookie：把浏览器 cookie 串写入 $CKF（或设 CJ_COOKIE）"; exit 1; fi
  # ⚠ curl -b <file> 要求 Netscape 格式；浏览器复制来的是 "name=value; name2=value2" 串
  #   → 统一压成一行后用 -H "Cookie: ..." 传，两种来源都能用
  CKHDR="$(tr -d '\r\n' < "$CKF" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')"
  echo "[usecookie] cookie 串长度=${#CKHDR}  前 24 字符=${CKHDR:0:24}..."
  # GET /api/groups 是受认证保护的端点（未登录 → 401 "请先登录"）→ 最干净的会话探针
  code=$(curl -s -H "Cookie: $CKHDR" -o /tmp/cj_ck.json -w '%{http_code}' "$BASE/api/groups")
  echo "[usecookie] HTTP $code"
  if [ "$code" = "200" ]; then
    echo "[usecookie] ✅ 会话有效"
    # 供 submit/result 复用：把 cookie 串落成通用 header 文件
    printf 'Cookie: %s\n' "$CKHDR" > "$HOME_CJ/cookie_hdr.txt"; chmod 600 "$HOME_CJ/cookie_hdr.txt"
    echo "[usecookie] 已生成 $HOME_CJ/cookie_hdr.txt，submit/result 会自动带上"
  else
    echo "[usecookie] ❌ 无效或过期："; head -c 300 /tmp/cj_ck.json; echo
  fi
  ;;
whoami)
  code=$(curl -s -b "$COOKIE" -o /tmp/cj_who.json -w '%{http_code}' \
        -X POST -H 'Content-Type: application/json' -d '{"page":1,"size":1}' \
        "$BASE/api/submissions/global/list")
  echo "[whoami] HTTP $code  ($([ "$code" = 200 ] && echo 会话有效 || echo 会话无效/需登录))"
  ;;
submit)
  pid=${1:-$EIGH_ID}; proj=${2:-proto}
  echo "[submit] problem=$pid  project=$proj"
  HDRF="$HOME_CJ/cookie_hdr.txt"
  CKARG=(-b "$COOKIE")
  if [ -f "$HDRF" ]; then CKARG=(-H "$(cat "$HDRF")"); echo "[submit] 使用 cookie_hdr.txt 会话（无密码通道）"; fi
  [ -f "$USERJ" ] || { echo "缺 $USERJ（先 login，或用 usecookie 后手工准备 userId）"; exit 1; }
  "$PY" - "$pid" "$proj" "$USERJ" > /tmp/cj_submit.json <<'PY'
import json,sys,pathlib
pid,proj,userj=sys.argv[1],sys.argv[2],sys.argv[3]
uid=json.load(open(userj))['_id']
P=pathlib.Path(proj)
need=["op_kernel/linalg_eigh_tiling.h","op_kernel/tiling_key_linalg_eigh.h",
      "op_host/linalg_eigh.cpp","op_kernel/linalg_eigh.cpp"]
for f in need:
    p=P/f
    if not p.is_file(): sys.exit(f"缺文件: {p}")
payload={"problemId":pid,"userId":uid,
 "tiling_h":(P/need[0]).read_text(encoding="utf-8"),
 "tiling_key_h":(P/need[1]).read_text(encoding="utf-8"),
 "host_cpp":(P/need[2]).read_text(encoding="utf-8"),
 "kernel_cpp":(P/need[3]).read_text(encoding="utf-8")}
print(json.dumps(payload,ensure_ascii=False))
PY
  [ $? -ne 0 ] && exit 1
  echo "[submit] payload $(wc -c < /tmp/cj_submit.json) bytes（4 份源码）"
  code=$(curl -s "${CKARG[@]}" -o /tmp/cj_submit_resp.json -w '%{http_code}' \
        -H 'Content-Type: application/json' --data-binary @/tmp/cj_submit.json \
        "$BASE/api/submissions/submit")
  echo "[submit] HTTP $code"; cat /tmp/cj_submit_resp.json; echo
  rm -f /tmp/cj_submit.json   # 含源码，用完即删
  ;;
result)
  [ -n "${1:-}" ] || { echo "用法: cj.sh result <submissionId>"; exit 1; }
  curl -s -b "$COOKIE" "$BASE/api/submissions/$1" -w '\n[HTTP %{http_code}]\n'
  ;;
latest)
  pid=${1:-$EIGH_ID}
  curl -s -b "$COOKIE" "$BASE/api/submissions/problem/$pid/latest" -w '\n[HTTP %{http_code}]\n'
  ;;
rank)
  pid=${1:-$EIGH_ID}
  curl -s "$BASE/api/problems/$pid/ranking?page=1&size=50" -o /tmp/cj_rank.json -w '[HTTP %{http_code}]\n'
  "$PY" - <<'PY'
import json
d=json.load(open('/tmp/cj_rank.json'))
rows=d.get('rows') or []
print(f"total={d.get('total')}")
for r in rows[:15]:
    t=[x.get('time') for x in (r.get('result') or [])]
    print(f" rank{r['rank']:>3} {str(r.get('score')):>7} {r['status']:<14} "
          f"{str(r.get('team',{}).get('team_name'))[:20]:<20} tmax={max(t) if t else '-'}")
PY
  ;;
*)
  sed -n '2,20p' "$0"
  ;;
esac

# ── 若平台要求验证码（当前实测**不需要**，登录直接成功）──────────────
#  1) 取验证码： curl -s -c ~/.cannjudge/cookies.txt https://cannjudge.cn/api/users/captcha
#     → {"captchaId":"...","image":"data:image/png;base64,..."}
#  2) 把 image 的 base64 存成 png 打开肉眼读 4 位字符
#  3) 在 login.json 里加两个字段后重新 login：
#     "captchaId":"<上一步的 captchaId>", "captchaCode":"<你读到的字符>"
