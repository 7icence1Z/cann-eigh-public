#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, re, json, gzip, time, html, urllib.request, urllib.parse, os, hashlib
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
os.makedirs(CACHE, exist_ok=True)

def get(url, referer=None, timeout=25):
    key = hashlib.sha1(url.encode()).hexdigest()[:20]
    cp = os.path.join(CACHE, key)
    if os.path.exists(cp):
        return open(cp, "rb").read().decode("utf-8", "replace")
    req = urllib.request.Request(url, headers={
        "User-Agent": UA,
        "Accept": "text/html,application/xhtml+xml,application/json,*/*",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        "Accept-Encoding": "gzip, deflate"})
    if referer: req.add_header("Referer", referer)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
            if r.headers.get("Content-Encoding") == "gzip": data = gzip.decompress(data)
            txt = data.decode("utf-8", "replace")
    except Exception as e:
        txt = "__ERROR__ %s" % e
    open(cp, "w", encoding="utf-8").write(txt)
    time.sleep(0.5)
    return txt

def strip_tags(s):
    s = re.sub(r"<script.*?</script>", " ", s, flags=re.S|re.I)
    s = re.sub(r"<style.*?</style>", " ", s, flags=re.S|re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()

def bing(q, count=30, first=1):
    url = "https://cn.bing.com/search?q=%s&count=%d&first=%d&mkt=zh-CN" % (urllib.parse.quote(q), count, first)
    h = get(url)
    out = []
    for m in re.finditer(r'<li class="b_algo".*?</li>', h, re.S):
        blk = m.group(0)
        tm = re.search(r'<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', blk, re.S)
        if not tm: continue
        sm = re.search(r'<p[^>]*>(.*?)</p>', blk, re.S)
        out.append((strip_tags(tm.group(2)), tm.group(1), strip_tags(sm.group(1)) if sm else ""))
    return out

def csdn(q, size=30):
    url = "https://so.csdn.net/api/v3/search?q=%s&t=all&p=1&s=0&tm=0&lv=-1&ft=0&l=&u=&ct=-1&pnt=-1&ry=-1&ss=-1&dct=-1&vco=-1&cc=-1&sc=-1&akt=-1&art=-1&ca=-1&prs=&pre=&ecc=-1&ebc=-1&urw=&ia=1&dId=&cl=-1&scl=-1&tcl=-1&platform=pc&ab_test_code_overlap=&ab_test_random_code=" % urllib.parse.quote(q)
    h = get(url, referer="https://so.csdn.net/so/search?q=" + urllib.parse.quote(q))
    try: j = json.loads(h)
    except Exception: return [("ERR", h[:300], "")]
    items = j.get("result_vos") or (j.get("data") or {}).get("items") or []
    out = []
    for it in items:
        out.append((strip_tags(it.get("title","")), it.get("url",""),
                    strip_tags(it.get("description","") or it.get("digest","") or "")[:250]))
    return out[:size]

def juejin(q, limit=20):
    url = "https://api.juejin.cn/search_api/v1/search?query=%s&id_type=0&cursor=0&limit=%d&search_type=0&aid=2608&uuid=0" % (urllib.parse.quote(q), limit)
    h = get(url, referer="https://juejin.cn/")
    try: j = json.loads(h)
    except Exception: return [("ERR", h[:300], "")]
    out = []
    for it in (j.get("data") or []):
        ri = it.get("result_model") or it
        ai = ri.get("article_info") or {}
        t = strip_tags(ai.get("title","") or ri.get("title",""))
        aid = ai.get("article_id","") or ri.get("article_id","")
        if t and aid:
            out.append((t, "https://juejin.cn/post/" + aid, strip_tags(ai.get("brief_content",""))[:250]))
    return out[:limit]

def bilibili(q, n=15):
    url = "https://api.bilibili.com/x/web-interface/search/type?search_type=video&keyword=%s&page=1" % urllib.parse.quote(q)
    h = get(url, referer="https://search.bilibili.com/")
    try: j = json.loads(h)
    except Exception: return [("ERR", h[:300], "")]
    out = []
    for it in ((j.get("data") or {}).get("result") or [])[:n]:
        out.append((strip_tags(it.get("title","")), it.get("arcurl",""), strip_tags(it.get("description",""))[:200]))
    return out

def zhihu(q, n=15):
    url = "https://www.zhihu.com/search?type=content&q=%s" % urllib.parse.quote(q)
    h = get(url)
    if h.startswith("__ERROR__") or len(h) < 3000: return [("(blocked/empty)", url, h[:150])]
    out = []
    for m in re.finditer(r'<h2[^>]*class="ContentItem-title"[^>]*>(.*?)</h2>', h, re.S):
        out.append((strip_tags(m.group(1)), url, ""))
    if not out:
        for m in re.finditer(r'"title":"(.*?)"', h):
            t = strip_tags(m.group(1))
            if len(t) > 6: out.append((t, url, ""))
    return out[:n]



def weixin(q, n=20):
    """搜狗微信 - 公众号文章搜索"""
    url = "https://weixin.sogou.com/weixin?type=2&query=%s&ie=utf8" % urllib.parse.quote(q)
    h = get(url, referer="https://weixin.sogou.com/")
    out = []
    for m in re.finditer(r'<div class="txt-box">(.*?)</div>\s*</div>', h, re.S):
        blk = m.group(0)
        tm = re.search(r'<h3>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', blk, re.S)
        if not tm: continue
        t = strip_tags(tm.group(1) if False else tm.group(2))
        link = tm.group(1)
        if link.startswith("/"): link = "https://weixin.sogou.com" + link
        am = re.search(r'class="account"[^>]*>(.*?)</(?:a|span)>', blk, re.S)
        acc = strip_tags(am.group(1)) if am else ""
        sm = re.search(r'<p class="txt-info"[^>]*>(.*?)</p>', blk, re.S)
        sn = strip_tags(sm.group(1)) if sm else ""
        out.append(("%s 【公众号:%s】" % (t, acc), link, sn[:250]))
    return out[:n]


def zhihu_note(q, n=1):
    return [("Zhihu 需登录/Cookie，本环境 403 不可检索", "https://www.zhihu.com/search?type=content&q=" + urllib.parse.quote(q), "见报告说明")]

MODES = {"bing": bing, "csdn": csdn, "juejin": juejin, "bili": bilibili, "zhihu": zhihu, "weixin": weixin}
if __name__ == "__main__":
    mode, q = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    res = MODES[mode](q, n)
    print("### %s :: %s -> %d" % (mode, q, len(res)))
    for t,u,d in res:
        print("* %s\n  %s\n  %s" % (t,u,d))
