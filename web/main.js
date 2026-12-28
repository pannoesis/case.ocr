/* Start, addresses, and what holds for every screen. NAME is only for the time before the server has said its name; the one other place
   that carries it is manifest.webmanifest, and <title> in index.html, which a phone reads before any script runs. */
import { el, say, wide, lying, plainName } from "./ui.js";
import { ask, on, line, listen, hush } from "./api.js";
import { List, Pair, store, hand, onHand, fetchList } from "./papers.js";
import { Desk } from "./desk.js";
import { forgetWidths } from "./model.js";
const NAME = "CaseOCR";
const app = document.getElementById("app"),
  cut = document.getElementById("cut");
let name = NAME,
  screen = null,
  me = null,
  from = false;
const show = (make) => {
  screen?.end?.();
  screen = null;
  app.replaceChildren();
  document.querySelectorAll("dialog").forEach((d) => d.close());
  screen = make();
  app.screen = screen;
};

/* ---- where we are: #/ or #/paper/<id>/<page>/<view> */
const where = () => {
  const [, a, id, n, view] = location.hash.split("/");
  return a === "paper" && id
    ? { id: decodeURIComponent(id), n: +n || 0, view }
    : a === "shared"
      ? { shared: true }
      : {};
};
function home(replace) {
  if (location.hash && location.hash !== "#/") {
    if (from && !replace) {
      from = false;
      return history.back();
    }
    history.replaceState(null, "", "#/");
  }
  route();
}
async function route() {
  if (!me) return;
  const w = where();
  if (w.shared) {
    history.replaceState(null, "", "#/");
    return shared();
  }
  if (!w.id) {
    document.title = name;
    from = false;
    return show(() => new List(app, name));
  }
  if (screen instanceof Desk && screen.id === w.id) {
    if (w.n && w.n !== screen.n) screen.turn(w.n);
    if (w.view && w.view !== screen.view) screen.show(w.view);
    return;
  }
  let e = store.list?.find((p) => p.id === w.id);
  if (!e) {
    try {
      e = await ask("/api/papers/" + encodeURIComponent(w.id));
    } catch (x) {
      if (x.code === 401) return;
      if (x.lost) {
        waitFor = route;
        return show(() => {
          app.replaceChildren(
            el(
              "main",
              "home",
              el(
                "div",
                "nothing",
                el("b", "", "No connection to CaseOCR"),
                el("p", "", "This page opens by itself when it is back."),
              ),
            ),
          );
          return {};
        });
      }
      say(x.message);
      return home(true);
    }
  }
  if (where().id !== w.id) return;
  document.title = `${plainName(e.name)}, ${name}`;
  show(() => new Desk(app, { ...e }, w.n, w.view, home));
}
let waitFor = null;
addEventListener("popstate", () => {
  if (screen instanceof Desk && screen.back() && where().id === screen.id) return;
  route();
});
addEventListener(
  "click",
  (e) => {
    const a = e.target.closest('a[href^="#/paper"]');
    if (a) from = true;
  },
  true,
);
onHand({
  enter: (t) => {
    screen?.end?.();
    screen = t;
    document.title = name;
  },
  home: () => {
    history.replaceState(null, "", "#/");
    route();
  },
  sent: async (id) => {
    try {
      await fetchList();
    } catch {}
    history.replaceState(null, "", "#/");
    if (id) {
      from = true;
      location.hash = `#/paper/${id}`;
    } else route();
  },
});

/* ---- this device is let in, or not */
async function start() {
  try {
    me = await ask("/api/me");
  } catch (e) {
    if (e.lost) {
      waitFor = start;
      if (!screen) {
        show(() => {
          app.replaceChildren(
            el(
              "main",
              "home",
              el("header", "home-bar", el("h1", "", name)),
              el(
                "div",
                "nothing",
                el("b", "", "No connection to CaseOCR"),
                el("p", "", "This page opens by itself when it is back."),
              ),
            ),
          );
          return {};
        });
      }
    } else if (e.code !== 401) {
      app.replaceChildren(el("main", "home", el("div", "nothing", el("b", "", e.message))));
    }
    return;
  }
  name = me.name || NAME;
  document.title = name;
  store.limits = me.limits || store.limits;
  listen();
  route();
}
/* the app is open to visitors: this browser gets a space of its own, once */
let visit = null;
async function visitor() {
  try {
    await ask("/api/visit", { method: "POST" });
    me = await ask("/api/me").catch(() => null);
    if (me) return start();
    throw new Error("This page keeps your papers apart with a cookie. Allow cookies for it, then open it again.");
  } catch (e) {
    if (e.lost) waitFor = start;
    show(() => {
      app.replaceChildren(el("main", "home", el("div", "nothing", el("b", "", e.message))));
      return {};
    });
  } finally {
    setTimeout(() => (visit = null), 3000);
  }
}
on("stranger", (v) => {
  if (screen instanceof Pair || visit) return;
  if (v.open && location.hash !== "#/pair") {
    name = v.name || name;
    me = null;
    hush();
    visit = visitor();
    return;
  }
  name = v.name || name;
  me = null;
  hush();
  show(
    () =>
      new Pair(app, name, () => {
        screen.end();
        screen = null;
        start();
      }),
  );
});
on("line", (gone) => {
  cut.hidden = !gone;
  document.body.toggleAttribute("data-cut", gone);
  cut.textContent = "No connection to CaseOCR. Trying again.";
  if (!gone && waitFor) {
    const f = waitFor;
    waitFor = null;
    f();
  }
});
addEventListener(
  "click",
  (e) => {
    if (line.cut && e.target.closest("[data-needs]")) {
      e.preventDefault();
      e.stopImmediatePropagation();
      say("No connection to CaseOCR. This works again when there is.");
    }
  },
  true,
);

/* ---- files dropped, pasted, or shared from the phone's own gallery */
const files = (e) => [...(e.dataTransfer?.files || e.clipboardData?.files || [])],
  carries = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
addEventListener("paste", (e) => {
  if (me && files(e).length && !e.target.closest?.("input")) {
    e.preventDefault();
    hand(files(e));
  }
});
addEventListener("dragover", (e) => {
  if (!carries(e) || !me) return;
  e.preventDefault();
  document.body.dataset.over = "";
});
addEventListener("dragleave", (e) => {
  if (!e.relatedTarget) delete document.body.dataset.over;
});
addEventListener("drop", (e) => {
  delete document.body.dataset.over;
  if (!carries(e)) return;
  e.preventDefault();
  if (me) hand(files(e));
});
async function shared() {
  route();
  const w = navigator.serviceWorker?.controller;
  if (!w) return;
  const c = new MessageChannel();
  c.port1.onmessage = (e) => {
    if (e.data?.length) hand(e.data);
  };
  w.postMessage("shared", [c.port2]);
}

/* ---- keys, the size of the screen, the keyboard of the phone */
addEventListener("keydown", (e) => {
  if (
    e.defaultPrevented ||
    e.ctrlKey ||
    e.metaKey ||
    e.altKey ||
    document.querySelector("dialog[open]") ||
    /^(INPUT|TEXTAREA)$/.test(e.target.tagName)
  )
    return;
  screen?.key?.(e);
});
let form = `${wide()}${lying()}`;
addEventListener("resize", () => {
  const f = `${wide()}${lying()}`;
  if (f === form || document.activeElement?.tagName === "INPUT") return;
  form = f;
  if (screen instanceof Desk) {
    const d = screen;
    show(() => new Desk(app, d.entry, d.n, where().view, home));
  } else if (screen instanceof List) route();
});
const vv = window.visualViewport,
  room = () => {
    const s = document.documentElement.style;
    if (vv.scale > 1.01) return;
    const less = innerHeight - vv.height > 80;
    s.setProperty("--room", less ? vv.height + "px" : "100dvh");
    s.setProperty("--shift", less ? vv.offsetTop + "px" : "0px");
  };
if (vv) {
  vv.addEventListener("resize", room);
  vv.addEventListener("scroll", room);
}
document.addEventListener("gesturestart", (e) => e.preventDefault()); // Safari's own zoom of the whole page

if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => {});
/* widths are measured only with the true letters */
const f = document.fonts;
Promise.race([
  Promise.all([
    f.load('400 20px "Case Reading"', "ሰ"),
    f.load('700 20px "Case Reading"', "ሰ"),
    f.load('400 20px "Case Reading Latin"', "a"),
    f.load('400 16px "Case Ui"', "a"),
    f.load('700 16px "Case Ui"', "a"),
  ]),
  new Promise((ok) => setTimeout(ok, 6000)),
])
  .catch(() => {})
  .finally(() => {
    forgetWidths();
    start();
  });
