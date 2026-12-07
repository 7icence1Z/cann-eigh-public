(function(){var o={};var sels=[".notifications-toasts",".notification-list-item",".monaco-alert",".activitybar .badge"];
for(var i=0;i<sels.length;i++){var e=document.querySelector(sels[i]);o[sels[i]]=e?(e.textContent||"").replace(/\s+/g," ").slice(0,240):null;}
o.title=document.title;o.ready=document.readyState;
return JSON.stringify(o);})();
