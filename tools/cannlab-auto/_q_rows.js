(function () {
  var xs = [].slice.call(document.querySelectorAll('.xterm'));
  var out = [];
  for (var i = 0; i < xs.length; i++) {
    var rows = xs[i].querySelectorAll('.xterm-rows .xterm-row');
    var lines = [];
    for (var r = 0; r < rows.length; r++) {
      var t = (rows[r].textContent || '').replace(/\s+$/, '');
      if (t.length) lines.push(t);
    }
    if (xs[i].offsetWidth === 0) continue;
    out.push({ i: i, w: xs[i].offsetWidth, nrows: rows.length, lines: lines.slice(-18) });
  }
  return JSON.stringify(out, null, 1);
})();
