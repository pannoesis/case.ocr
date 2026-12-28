/* The list of papers, handing one in, and letting this device in. */
import {
  el,
  btn,
  icoBtn,
  icon,
  say,
  sheet,
  way,
  askName,
  askDelete,
  many,
  wide,
  when,
  stamp,
  isDark,
  turnLook,
  plainName,
} from "./ui.js";
import { ask, on, line, send, url, fetchFile, Problem } from "./api.js";
import { join, CannotOpen } from "./join.js";
import { downloads, size } from "./download.js";
import { demo, hero, samples, rest } from "./front.js";

export const store = { list: null, limits: { file: 95 << 20 } };
const heads = new Map(); // the strip of its own head, once fetched
on("paper", (p) => {
  if (!store.list) return;
  const i = store.list.findIndex((q) => q.id === p.id);
  if (p.gone) {
    if (i >= 0) store.list.splice(i, 1);
    const h = heads.get(p.id);
    h?.src && URL.revokeObjectURL(h.src);
    heads.delete(p.id);
  } else if (i >= 0) {
    const pages = store.list[i].pages;
    store.list[i] = pages ? { ...p, pages } : p;
  } else {
    store.list.unshift(p);
    store.list.sort((a, b) => (a.id < b.id ? 1 : -1));
  }
});
export async function fetchList() {
  store.list = (await ask("/api/papers")).papers;
  return store.list;
}

const progress = (e) =>
  e.stage === "opening"
    ? "Opening the file"
    : e.stage === "reading"
      ? e.count > 1
        ? `Reading page ${e.now || Math.min(e.done + 1, e.count)} of ${e.count}`
        : "Reading this page"
      : "Waiting to be read";
function stateOf(e) {
  if (e.error) return el("span", "paper-state bad", e.error);
  const n = e.unsure + e.unread,
    pages = e.count > 1 ? `${e.count} pages, ` : "",
    s = el("span", "paper-state"),
    bad = e.failed ? (e.count > 1 ? `, ${many(e.failed, "page", "pages")} not read` : "") : "";
  if (e.busy) {
    s.classList.add("busy");
    s.textContent = progress(e);
    return s;
  }
  if (e.failed && e.count <= 1) {
    s.classList.add("bad");
    s.textContent = "This page could not be read";
    return s;
  }
  if (!e.words && !e.unread) {
    s.textContent = pages + (e.count > 1 ? "nothing written was found" : "Nothing written was found") + bad;
    return s;
  }
  if (n || e.wrong) {
    s.append(pages);
    if (n) s.append(el("span", "wave", String(n)), " to check");
    if (e.wrong) s.append(`${n ? ", " : ""}${e.wrong} marked wrong`);
    s.append(bad);
  } else if (e.fixed) {
    s.classList.add("ok");
    s.textContent = pages + (pages ? "no doubtful words left" : "No doubtful words left") + bad;
  } else s.textContent = pages + (pages ? "no doubtful words" : "No doubtful words") + bad;
  return s;
}

const mark = () => {
  const m = el("img", "mark");
  m.src = "/icons/icon.svg";
  m.alt = "";
  return m;
};
export class List {
  constructor(app, name, open) {
    Object.assign(this, { app, open, cards: new Map() });
    this.root = el("main", "home");
    this.drawer = el("div", "drawer");
    const lamp = (this.lamp = icoBtn("", "dark", () => turnLook()));
    this.lampLook = () => {
      lamp.replaceChildren(icon(isDark() ? "light" : "dark"));
      const t = isDark() ? "Light" : "Dark";
      lamp.setAttribute("aria-label", t);
      lamp.title = t;
    };
    this.lampLook();
    addEventListener("look", this.lampLook);
    const { input, cam } = inputs();
    const photo = btn("main", "Take a photo", () => cam.click(), "cam"),
      files = btn(
        wide() ? "main" : "second",
        wide() ? "Choose a picture or PDF" : "Choose files",
        () => input.click(),
        "file",
      );
    photo.dataset.needs = files.dataset.needs = "";
    this.root.append(
      el("header", "home-bar", el("h1", "", mark(), name), lamp),
      hero(
        name,
        store.limits,
        el(
          "div",
          "ways",
          wide() ? null : photo,
          files,
          el("p", "hint", "or drop it anywhere, or paste a picture"),
          input,
          cam,
        ),
      ),
      el("section", "part mine", el("h2", "", "Your papers"), this.drawer),
      samples((id) => (location.hash = `#/paper/${id}`)),
      ...rest(),
    );
    this.demo = demo();
    this.root.querySelector(".hero").append(this.demo);
    app.replaceChildren(this.root);
    this.draw();
    this.off = [
      on("paper", () => this.draw()),
      on("again", () =>
        fetchList().then(
          () => this.draw(),
          () => {},
        ),
      ),
    ];
    fetchList().then(
      () => this.draw(),
      (e) => {
        if (!store.list && !this.gone) this.draw(e);
      },
    );
    this.io = new IntersectionObserver(
      (L) =>
        L.forEach((e) => {
          if (e.isIntersecting) e.target.near?.();
        }),
      { root: this.root, rootMargin: "300px" },
    );
  }
  end() {
    this.gone = true;
    this.demo.end();
    this.off.forEach((f) => f());
    this.io.disconnect();
    removeEventListener("look", this.lampLook);
  }
  draw(problem) {
    if (this.gone) return;
    this.root.dataset.has = store.list ? (store.list.length ? "some" : "none") : problem ? "some" : "";
    if (!store.list) {
      this.drawer.replaceChildren(
        problem
          ? el(
              "div",
              "nothing",
              el("b", "", problem.lost ? "No connection to CaseOCR" : "The papers could not be fetched"),
              el("p", "", problem.lost ? "Your papers show here when it is back." : problem.message),
            )
          : "",
      );
      return;
    }
    if (!store.list.length) {
      this.cards.clear();
      this.drawer.replaceChildren(); // the front page says what to do
      return;
    }
    const want = store.list.map((e) => this.card(e));
    [...this.drawer.children].forEach((c) => {
      if (!want.includes(c)) c.remove();
    });
    want.forEach((c, i) => {
      if (this.drawer.children[i] !== c) this.drawer.insertBefore(c, this.drawer.children[i] || null);
    });
    for (const id of this.cards.keys()) if (!store.list.some((e) => e.id === id)) this.cards.delete(id);
  }
  card(e) {
    let c = this.cards.get(e.id);
    const mark = JSON.stringify([
      e.name,
      e.stage,
      e.done,
      e.count,
      e.unsure,
      e.wrong,
      e.unread,
      e.fixed,
      e.failed,
      e.error,
      e.now,
      new Date().toDateString(),
    ]);
    if (c?.mark === mark) return c;
    if (!c) {
      c = el("article", "paper");
      this.cards.set(e.id, c);
      c.head = el("div", "paper-head");
      c.link = el("a", "paper-open");
      c.link.href = `#/paper/${e.id}`;
      c.foot = el("div", "paper-foot");
      c.dots = icoBtn("More", "more", () => this.more(e.id));
      c.append(c.head, c.link, c.foot);
      let t;
      const hold = (ev) => {
          if (ev.target.closest("button")) return;
          clearTimeout(t);
          t = setTimeout(() => {
            c.held = true;
            navigator.vibrate?.(8);
            this.more(e.id);
          }, 520);
        },
        off = () => clearTimeout(t);
      c.addEventListener("pointerdown", hold);
      for (const k of ["pointerup", "pointercancel", "pointermove", "pointerleave"])
        c.addEventListener(k, (ev) => {
          if (k !== "pointermove" || Math.hypot(ev.movementX, ev.movementY) > 3) off();
        });
      c.addEventListener("contextmenu", (ev) => {
        if (matchMedia("(pointer:coarse)").matches) ev.preventDefault();
      });
      c.link.addEventListener("click", (ev) => {
        if (c.held) {
          ev.preventDefault();
          c.held = false;
        }
      });
      c.near = () => this.strip(e.id, c);
      queueMicrotask(() => this.io.observe(c));
    }
    c.mark = mark;
    c.link.setAttribute("aria-label", plainName(e.name));
    c.foot.replaceChildren(el("b", "", plainName(e.name)), el("time", "", when(e.added)), stateOf(e), c.dots);
    if (c.isConnected) this.strip(e.id, c);
    return c;
  }
  /* the head of the paper itself, cut so that its first writing shows */
  async strip(id, c) {
    const e = store.list?.find((p) => p.id === id);
    if (!e || this.gone || e.stage === "opening") return;
    if (e.error && !e.count) return c.head.classList.add("paper-none"); // there is no picture of a file before it is opened
    const read = e.done > 0 && !e.error,
      h = heads.get(id) ?? {};
    if (h.src && c.shown !== h.src) this.place(c, h);
    if (h.busy || h.read || (h.src && !read) || (e.error && !e.done && h.tried)) return;
    heads.set(id, h);
    h.busy = true;
    try {
      const first = read ? await ask(`/api/papers/${id}/pages/1`).catch(() => null) : null,
        there = first && !first.wait && first.width > 0,
        f = await fetchFile(there ? url.picture(id, 1, 800) : url.original(id, 1, 800)),
        old = h.src;
      h.src = URL.createObjectURL(f.blob);
      h.read = !!there || (read && !!first && !first.wait);
      h.up = 0;
      if (there) {
        const tops = first.blocks
          .flatMap((b) => b.runs || b.label || [])
          .concat(first.blocks.flatMap((b) => b.cells?.flatMap((q) => q.runs) || []))
          .map((r) => r.box);
        if (tops.length) {
          const t = tops.reduce((a, b) => (b[1] < a[1] ? b : a));
          h.up = Math.max(0, t[1] - (t[3] - t[1]) * 0.9) / first.height;
        }
      }
      if (!this.gone) this.place(c, h);
      if (old) setTimeout(() => URL.revokeObjectURL(old), 500);
    } catch {
      if (!e.busy) {
        h.tried = true;
        if (!h.src) c.head.classList.add("paper-none");
      } else if ((h.asked = (h.asked || 0) + 1) < 30)
        setTimeout(() => {
          if (!this.gone && c.isConnected) this.strip(id, c);
        }, 700);
    }
    h.busy = false;
    if (!h.read && store.list?.find((p) => p.id === id)?.done && !h.again) {
      h.again = true;
      this.strip(id, c);
    }
  }
  place(c, h) {
    const im = new Image();
    im.alt = "";
    im.draggable = false;
    im.onload = () => {
      if (c.shown !== h.src) return;
      c.head.classList.remove("paper-none");
      c.head.replaceChildren(im);
    };
    c.shown = h.src;
    im.style.setProperty("--up", -h.up * 100 + "%");
    im.src = h.src;
  }
  more(id) {
    const e = store.list.find((p) => p.id === id);
    if (!e) return;
    const list = el("div", "way-list"),
      d = sheet(plainName(e.name), list),
      row = (t, fn, cls = "") => {
        const b = way(t, "", () => {
          d.close();
          fn();
        });
        b.className += cls;
        b.dataset.needs = "";
        list.append(b);
      };
    row("Change the name", async () => {
      const v = await askName("Change the name", plainName(e.name));
      if (v && v !== plainName(e.name))
        try {
          await ask(`/api/papers/${id}/name`, { method: "POST", json: { name: v } });
        } catch (x) {
          say(x.message);
        }
    });
    if (e.done) row("Download", () => downloads({ id, entry: e }, null));
    row(
      "Delete",
      async () => {
        if (await askDelete())
          try {
            await ask("/api/papers/" + id, { method: "DELETE" });
            store.list = store.list.filter((p) => p.id !== id);
            this.draw();
          } catch (x) {
            say(x.message);
          }
      },
      " way-doubt",
    );
  }
}

/* ---- handing papers in */
export function inputs(more) {
  const make = (accept, cap) => {
    const i = el("input");
    i.type = "file";
    i.accept = accept;
    i.hidden = true;
    if (cap) i.setAttribute("capture", "environment");
    else i.multiple = true;
    i.onchange = () => {
      const L = [...i.files];
      i.value = "";
      if (L.length) (more || hand)(L, cap);
    };
    return i;
  };
  return { input: make("image/*,application/pdf"), cam: make("image/*", true) };
}
let nav,
  tray = null;
export const onHand = (f) => (nav = f);
const isPdf = (f) => f.type === "application/pdf" || /\.pdf$/i.test(f.name),
  isPicture = (f) => f.type.startsWith("image/") || /\.(jpe?g|png|webp|heic|heif|gif|bmp|tiff?)$/i.test(f.name);
export function hand(files, camera) {
  // PDFs go at once; pictures are laid out first
  files = [...files];
  const good = files.filter((f) => isPdf(f) || isPicture(f));
  if (good.length < files.length)
    say(
      good.length
        ? "Only pictures and PDFs can be read. The others were left out."
        : "Only pictures and PDFs can be read.",
    );
  if (!good.length) return;
  if (line.cut) return say("No connection to CaseOCR. Try again in a moment.");
  if (tray?.open) return tray.add(good, camera);
  const pdf = good.filter(isPdf),
    pics = good.filter((f) => !isPdf(f));
  if (pdf.length) new Tray(pdf, camera, nav, pics).sendEach();
  else tray = new Tray(pics, camera, nav);
}
class Tray {
  constructor(files, camera, nav, after = []) {
    this.pages = files.map((f) => this.leaf(f, camera));
    Object.assign(this, { nav, after, open: true });
    this.app = document.getElementById("app");
    tray = this;
    nav.enter(this);
    this.draw();
  }
  leaf(f, camera) {
    return { f, camera, url: !isPdf(f) ? URL.createObjectURL(f) : "", name: camera ? `Paper ${stamp()}` : f.name };
  }
  add(files, camera) {
    if (files.some(isPdf) && this.pages.length) {
      say("A PDF is a paper of its own. Add it after this one.");
      files = files.filter((f) => !isPdf(f));
    }
    this.pages.push(...files.map((f) => this.leaf(f, camera)));
    this.note = "";
    this.draw();
  }
  end() {
    this.open = false;
    this.gone = true;
    this.pages.forEach((p) => p.url && URL.revokeObjectURL(p.url));
    if (tray === this) tray = null;
  }
  cancel() {
    this.end();
    this.nav.home();
  }
  draw() {
    if (this.gone) return;
    const L = this.pages,
      n = L.length;
    if (!n) return this.cancel();
    const { input, cam } = inputs((f, c) => this.add(f, c)),
      touch = matchMedia("(pointer:coarse)").matches;
    const grid = el(
      "div",
      "tray",
      L.map((p, i) => {
        const move = (d) => {
            const [x] = L.splice(i, 1);
            L.splice(i + d, 0, x);
            this.draw();
            this.root
              .querySelectorAll(".tray-page")
              [i + d]?.querySelector(d < 0 ? ".earlier" : ".later")
              ?.focus();
          },
          im = el("img");
        if (p.url) {
          im.src = p.url;
          im.alt = `Page ${i + 1}`;
          im.draggable = false;
          im.onerror = () => {
            im.replaceWith(el("span", "tray-pdf", "No preview here"));
            p.dark = true;
          };
        }
        const a = btn("text earlier", "Earlier", () => move(-1)),
          b = btn("text later", "Later", () => move(1));
        a.disabled = !i;
        b.disabled = i === n - 1;
        const f = el(
          "figure",
          "tray-page",
          el(
            "div",
            "tray-face",
            p.url ? im : el("span", "tray-pdf", "PDF"),
            icoBtn(`Take page ${i + 1} out`, "x", () => {
              p.url && URL.revokeObjectURL(p.url);
              L.splice(i, 1);
              this.note = "";
              this.draw();
            }),
          ),
          el("figcaption", "", `Page ${i + 1}`),
          n > 1 ? el("div", "tray-move", a, b) : null,
        );
        f.draggable = n > 1 && !touch;
        f.ondragstart = (e) => {
          e.dataTransfer.setData("text/plain", String(i));
          e.dataTransfer.effectAllowed = "move";
          this.drag = i;
        };
        f.ondragover = (e) => {
          if (this.drag !== undefined) {
            e.preventDefault();
            f.dataset.into = "";
          }
        };
        f.ondragleave = () => delete f.dataset.into;
        f.ondragend = () => {
          this.drag = undefined;
        };
        f.ondrop = (e) => {
          if (this.drag === undefined) return;
          e.preventDefault();
          e.stopPropagation();
          const [x] = L.splice(this.drag, 1);
          L.splice(i, 0, x);
          this.drag = undefined;
          this.draw();
        };
        return f;
      }),
      el(
        "div",
        "tray-add",
        btn("tray-more", "Add a page", () => (L.at(-1).camera ? cam : input).click(), "add"),
        L.at(-1).camera
          ? btn("text", "From files", () => input.click())
          : touch
            ? btn("text", "With the camera", () => cam.click())
            : null,
      ),
    );
    const one = btn("main", n > 1 ? "Read as one paper" : "Read this paper", () =>
        n > 1 ? this.sendOne() : this.sendEach(),
      ),
      each = n > 1 ? btn("second", "Read as separate papers", () => this.sendEach()) : null;
    one.dataset.needs = "";
    if (each) each.dataset.needs = "";
    this.root = el(
      "main",
      "home home-tray",
      el(
        "header",
        "home-bar",
        el("h1", "", many(n, "page", "pages")),
        btn("text", "Cancel", () => this.cancel()),
      ),
      this.note
        ? el(
            "p",
            "tray-note",
            this.note,
            this.alone ? btn("text", `Send page ${this.alone} by itself`, () => this.sendAlone()) : null,
          )
        : null,
      grid,
      el("div", "ways", one, each, input, cam),
    );
    this.app.replaceChildren(this.root);
  }
  sending(text) {
    if (!this.box) {
      this.box = el(
        "main",
        "home sending",
        el(
          "div",
          "sending-box",
          this.pages[0]?.url && !this.pages[0].dark
            ? Object.assign(el("img"), { src: this.pages[0].url, alt: "" })
            : icon("file"),
          (this.said = el("p", "")),
        ),
      );
      this.app.replaceChildren(this.box);
    }
    this.said.textContent = text;
  }
  async put(file, name, of = "") {
    const max = store.limits.file;
    if (file.size > max)
      throw new Problem(
        `This file is larger than ${Math.round(max / 1048576) || size(max)}${max >= 1048576 ? " MB" : ""}. It has ${size(file.size)}.`,
        413,
      );
    const M = (v) => (v / 1048576).toFixed(file.size < 1e7 ? 1 : 0);
    this.sending(`Sending${of}, 0 of ${M(file.size)} MB`);
    return send(file, name, (a, b) =>
      this.sending(a >= b ? `Sent${of}. Waiting to be read` : `Sending${of}, ${M(a)} of ${M(b)} MB`),
    );
  }
  async run(job) {
    this.note = "";
    this.alone = 0;
    try {
      const id = await job();
      this.end();
      this.after.length ? (tray = new Tray(this.after, false, this.nav)) : this.nav.sent(id);
    } catch (e) {
      this.box = null;
      if (this.gone) return;
      this.alone = e instanceof CannotOpen ? e.n : 0;
      this.note = e.code
        ? e.message
        : e instanceof CannotOpen
          ? e.message
          : "It did not arrive. Your pages are still here.";
      this.draw();
      if (!e.code && !this.alone) this.root.querySelector(".main span").textContent = "Send again";
    }
  }
  sendOne() {
    return this.run(async () => {
      const f = await join(
          this.pages.map((p) => p.f),
          (n) => this.sending(`Putting page ${n} of ${this.pages.length} in`),
        ),
        p = this.pages[0];
      return this.put(f, p.camera ? p.name : p.name.replace(/\.\w{2,5}$/, ""));
    });
  }
  sendEach() {
    return this.run(async () => {
      let id;
      const all = this.pages.length;
      for (let k = 1; this.pages.length; k++) {
        const p = this.pages[0];
        id = await this.put(p.f, p.name, all > 1 ? ` ${k} of ${all}` : "");
        if (this.pages.length === 1) break;
        this.pages.shift();
        if (p.url) URL.revokeObjectURL(p.url);
        this.box = null;
      }
      return all > 1 ? "" : id;
    });
  }
  async sendAlone() {
    const i = this.alone - 1,
      p = this.pages[i];
    this.note = "";
    this.alone = 0;
    try {
      await this.put(p.f, p.name);
      this.pages.splice(i, 1);
      say("It was sent as a paper of its own.");
    } catch (e) {
      this.note = e.code ? e.message : "It did not arrive. Your pages are still here.";
    }
    this.box = null;
    this.draw();
  }
}

/* ---- this device is not known yet */
export class Pair {
  constructor(app, name, done) {
    Object.assign(this, { app, done });
    this.box = el("div", "pair-box");
    app.replaceChildren(el("main", "home pair", el("header", "home-bar", el("h1", "", name)), this.box));
    this.see = () => {
      if (!document.hidden && this.wait) this.look();
    };
    document.addEventListener("visibilitychange", this.see);
    this.begin();
  }
  end() {
    this.gone = true;
    clearTimeout(this.timer);
    document.removeEventListener("visibilitychange", this.see);
  }
  async begin() {
    this.wait = null;
    let v;
    try {
      v = await ask("/api/pair", { method: "POST" });
    } catch (e) {
      if (this.gone) return;
      this.box.replaceChildren(
        el("p", "", e.lost ? "No connection to CaseOCR." : e.message),
        btn("second", "Try again", () => this.begin()),
      );
      return;
    }
    if (this.gone) return;
    const code = el("output", "code", v.code);
    code.setAttribute("aria-label", [...v.code].join(" "));
    this.wait = v.wait;
    this.box.replaceChildren(
      el("p", "", "This device is not known yet. On the computer that runs this app, allow the device that shows"),
      code,
      el("p", "soft", `This page opens by itself once it is allowed. The code is good for ${v.minutes} minutes.`),
    );
    this.again();
  }
  again() {
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.look(), 3000);
  } // 200 looks in ten minutes; the server allows 600
  async look() {
    clearTimeout(this.timer);
    if (this.gone || document.hidden || this.busy) return;
    this.busy = true;
    try {
      const v = await ask("/api/pair/" + this.wait);
      if (v.ok) {
        this.busy = false;
        return this.done();
      }
      this.again();
    } catch (e) {
      if (e.lost) this.again();
      else {
        this.wait = null;
        this.box.replaceChildren(
          el("p", "", e.code === 410 ? "This code is no longer good." : e.message),
          btn("main", "New code", () => this.begin()),
        );
      }
    }
    this.busy = false;
  }
}
