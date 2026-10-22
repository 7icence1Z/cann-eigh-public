/* ────────────────────────────────────────────────────────────────
   CANNJudge 登录态提取（浏览器 Console 里跑，确认已登录后）
   背景：本站是 GitCode OAuth 登录 → 没有原生密码 → CLI 密码登录走不通
        唯一出路 = 复用你浏览器里这条已认证的会话
   步骤：https://cannjudge.cn 打开并登录 → F12 → Console → 粘贴本文 → 回车
        把输出【整段】贴回来
   ──────────────────────────────────────────────────────────────── */
(async () => {
  const L = (...a) => console.log('%c[CJ]', 'color:#0a0;font-weight:bold', ...a);
  const R = {};

  // ── ① cookie ────────────────────────────────────────────────
  R.docCookie = document.cookie || '(空：cookie 是 HttpOnly，需从 Application 面板复制)';

  // ── ② 探测端点（用浏览器自己的 session，看真实状态码）────────
  const cands = [
    ['GET',  '/api/problems/6ab0f890b0477ec41e3146a7'],
    ['GET',  '/api/contests/list'],
    ['GET',  '/api/users/captcha'],
    ['POST', '/api/submissions/global/list', {page:1,size:1}],
    ['POST', '/api/submissions/list',        {page:1,size:1}],
    ['GET',  '/api/users/me'],
    ['GET',  '/api/teams/mine'],
    ['GET',  '/api/user/info'],
  ];
  R.probe = [];
  for (const [m, u, b] of cands) {
    try {
      const r = await fetch(u, {
        method: m,
        headers: b ? {'Content-Type':'application/json'} : {},
        body: b ? JSON.stringify(b) : undefined,
      });
      const t = await r.text();
      R.probe.push(`${m} ${u} → ${r.status}  ${t.slice(0,180).replace(/\s+/g,' ')}`);
    } catch (e) { R.probe.push(`${m} ${u} → ERR ${e}`); }
  }

  // ── ③ 从页面/存储里翻 userId ────────────────────────────────
  const j = {};
  for (const s of [localStorage, sessionStorage]) {
    for (let i=0;i<s.length;i++){ const k=s.key(i); j[k]=String(s.getItem(k)||'').slice(0,200); }
  }
  R.storage = JSON.stringify(j, null, 1).slice(0, 1200);
  const html = document.documentElement.innerHTML;
  const ids = [...new Set((html.match(/[0-9a-f]{24}/g)||[]))].slice(0,10);
  R.pageIds = ids.join('  ') || '(页面 HTML 里没有 24 位 hex)';
  const m = R.docCookie.match(/(?:^|;\s*)([^=]+)=/g);
  R.cookieNames = (m||[]).join(' | ') || '(无)';

  L('① docCookie :', R.docCookie);
  L('② cookieNames:', R.cookieNames);
  L('③ pageIds    :', R.pageIds);
  L('④ storage    :\n', R.storage);
  L('⑤ probe      :\n' + R.probe.join('\n'));
  L('★ 请把以上【全部】内容复制给我');
  return JSON.stringify(R, null, 1);
})();
