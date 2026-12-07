(() => {
  const u = location.origin + '/devdesktop/webide/instance/891dcf941ba94582a3ede9b8df24c54f?folder=/mnt/workspace&_r=' + Date.now();
  location.href = u;
  return JSON.stringify({ navigating: u });
})()
