const key='signbridge-ui-v1';
self.addEventListener('install',event=>event.waitUntil(caches.open(key).then(c=>c.addAll(['/','/style.css','/app.js','/capture.js'])).then(()=>self.skipWaiting())));
self.addEventListener('activate',event=>event.waitUntil(self.clients.claim()));
self.addEventListener('fetch',event=>{
  const u=new URL(event.request.url);
  if(event.request.method==='GET' && u.origin===self.location.origin && ['/','/style.css','/app.js','/capture.js'].includes(u.pathname))
    event.respondWith(fetch(event.request).catch(()=>caches.match(event.request)));
});
