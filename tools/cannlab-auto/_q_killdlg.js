(function () {
  var res = { texts: [], clicked: null, remaining: null };
  var btns = [].slice.call(document.querySelectorAll(
    '.monaco-alert .monaco-button, .monaco-dialog-box .monaco-button, .monaco-alert button, .monaco-dialog-box button'
  ));
  for (var i = 0; i < btns.length; i++) {
    var t = (btns[i].textContent || '').replace(/\s+/g, ' ').trim();
    res.texts.push(t);
  }
  var prefer = ['\u53d6\u6d88', '\u7a0d\u540e', '\u5173\u95ed', '\u4e0d\u66f4\u65b0', '\u5426', '\u4e0d\u8981', 'Cancel', 'Later', 'Close', 'No'];
  var pick = -1;
  for (var p = 0; p < prefer.length && pick < 0; p++) {
    for (var j = 0; j < res.texts.length; j++) {
      if (res.texts[j] === prefer[p] || res.texts[j].indexOf(prefer[p]) === 0) { pick = j; break; }
    }
  }
  if (pick < 0 && btns.length) pick = btns.length - 1;
  if (pick >= 0) {
    res.clicked = res.texts[pick];
    btns[pick].click();
  }
  var a = document.querySelector('.monaco-alert');
  res.remaining = a ? (a.textContent || '').replace(/\s+/g, ' ').slice(0, 160) : null;
  return JSON.stringify(res);
})();
