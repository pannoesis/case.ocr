/* Keeps the app's own files so that it can open and say so when the server is off. Never anything under /api, never a paper.
   Pictures shared from the phone's gallery pass through here in memory only, on their way to the page. */
const KEEP = "app-2",
  FILES = [
    "/",
    "/app.css",
    "/main.js",
    "/ui.js",
    "/api.js",
    "/model.js",
    "/picture.js",
    "/stage.js",
    "/layout.js",
    "/reading.js",
    "/word.js",
    "/desk.js",
    "/download.js",
    "/join.js",
    "/papers.js",
    "/front.js",
    "/front/letter.jpg",
    "/trace.worker.js",
    "/manifest.webmanifest",
    "/icons/icon.svg",
    "/icons/icon-192.png",
    "/fonts/ui.ttf",
    "/fonts/ui-bold.ttf",
    "/fonts/reading.ttf",
    "/fonts/reading-bold.ttf",
    "/fonts/reading-latin.ttf",
    "/fonts/ui-eth.ttf",
  ];
let shared = [];
addEventListener("install", (e) =>
  e.waitUntil(
    caches
      .open(KEEP)
      .then((c) => c.addAll(FILES))
      .then(() => skipWaiting()),
  ),
);
addEventListener("activate", (e) =>
  e.waitUntil(
    caches
      .keys()
      .then((L) => Promise.all(L.filter((k) => k !== KEEP).map((k) => caches.delete(k))))
      .then(() => clients.claim()),
  ),
);
addEventListener("message", (e) => {
  if (e.data === "shared") {
    e.ports[0].postMessage(shared);
    shared = [];
  }
});
addEventListener("fetch", (e) => {
  const u = new URL(e.request.url);
  if (u.origin !== location.origin || u.pathname.startsWith("/api/")) return;
  if (e.request.method === "POST" && u.pathname === "/share")
    return e.respondWith(
      e.request.formData().then(
        (f) => {
          shared = f.getAll("files").filter((x) => x instanceof File);
          return Response.redirect("/#/shared", 303);
        },
        () => Response.redirect("/", 303),
      ),
    );
  if (e.request.method !== "GET") return;
  const key = e.request.mode === "navigate" ? "/" : u.pathname;
  e.respondWith(
    (async () => {
      const c = await caches.open(KEEP);
      try {
        const r = await fetch(e.request);
        if (r.ok && r.type === "basic") {
          const kind = r.headers.get("content-type") || "";
          if (FILES.includes(key) && !(key !== "/" && kind.includes("text/html"))) e.waitUntil(c.put(key, r.clone()));
          return r;
        }
        if (r.status < 500 && r.status !== 404) return r;
        return (await c.match(key)) || r;
      } catch (x) {
        const r = await c.match(key);
        if (r) return r;
        throw x;
      }
    })(),
  );
});
