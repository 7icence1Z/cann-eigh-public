(function () {
  var out = { tabs: [], clicked: null, sizes: [] };
  var tabs = [].slice.call(document.querySelectorAll('.tab'));
  for (var i = 0; i < tabs.length; i++) {
    var t = (tabs[i].textContent || '').replace(/\s+/g, ' ').trim().slice(0, 60);
    out.tabs.push(t);
  }
  // 找标题里带「终端 1」的标签页（最朴素的那个终端）
  for (var k = 0; k < tabs.length; k++) {
    var txt = (tabs[k].textContent || '');
    if (txt.indexOf('\u7ec8\u7aef 1') >= 0) {
      var lab = tabs[k].querySelector('.label-name, .monaco-icon-label, .label');
      (lab || tabs[k]).click();
      out.clicked = k;
      break;
    }
  }
  var xs = [].slice.call(document.querySelectorAll('.xterm'));
  for (var m = 0; m < xs.length; m++) {
    var w = xs[m].closest('.terminal-wrapper');
    out.sizes.push({
      i: m,
      w: xs[m].offsetWidth,
      h: xs[m].offsetHeight,
      active: !!(w && w.classList.contains('active'))
    });
  }
  return JSON.stringify(out);
})();
