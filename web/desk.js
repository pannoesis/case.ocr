/* One paper: the frame round the paper that opens and its reading. On a phone one above the other, on a wide screen side by side. */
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
  clamp,
  many,
  wide,
  lying,
  isDark,
  turnLook,
  keepOnDevice,
  onDevice,
  calm,
  plainName,
} from "./ui.js";
import { ask, on, line, url, fetchFile } from "./api.js";
import { Page, withFix } from "./model.js";
import { Picture } from "./picture.js";
import { Stage, buzz } from "./stage.js";
import { Reading } from "./reading.js";
import { WordTools } from "./word.js";
import { downloads } from "./download.js";
const VIEWS = [
    ["paper", "Paper"],
    ["layout", "Layout"],
    ["text", "Text"],
    ["fields", "Fields"],
    ["tables", "Tables"],
    ["json", "JSON"],
  ],
  closed = new Set();
let moved = !!onDevice("moved");

export class Desk {
  constructor(app, entry, n, view, home) {
    this.form = wide() ? "wide" : lying() ? "lying" : "phone";
    Object.assign(this, { app, entry, id: entry.id, n: n || 0, home, tries: Promise.resolve(), todo: [], offs: [] });
    this.view = VIEWS.some((v) => v[0] === view) ? view : "";
    if (!this.view || (this.form !== "phone" && this.view === "paper"))
      this.view = this.form === "phone" ? "paper" : "layout";
    this.root = el("main", "desk");
    this.root.dataset.form = this.form;
    this.stageEl = el("section", "stage");
    this.stageEl.setAttribute("aria-label", "The paper, open at the line you are checking");
    this.rail = el("div", "rail");
    this.foot = el("div", "foot");
    this.tabs = el("nav", "tabs");
    this.tabs.setAttribute("aria-label", "Ways to see this page");
    this.side = el("section", "side");
    this.side.setAttribute("aria-label", "What was read");
    this.strip = el("div", "strip");
    this.strip.hidden = true;
    this.live = el("div", "unseen");
    this.live.setAttribute("aria-live", "polite");
    this.title = el("b", "bar-name", plainName(entry.name));
    this.pager = el("div", "pager");
    const down =
        this.form === "wide"
          ? btn("text bar-down", "Download", (e) => downloads(this, e.currentTarget), "down")
          : icoBtn("Download", "down", (e) => downloads(this, e.currentTarget)),
      more = icoBtn("More", "more", () => this.more());
    this.bar = el(
      "header",
      "bar",
      icoBtn("All papers", "back", () => home()),
      this.title,
      this.pager,
      this.form === "lying" ? this.tabs : null,
      down,
      more,
    );
    this.box = el("div", "stagebox", this.stageEl, this.rail);
    this.grip = this.makeGrip();
    this.right = this.form === "wide" ? el("div", "right", this.tabs, this.side) : el("div", "right", this.side);
    this.root.append(
      this.bar,
      this.strip,
      this.box,
      this.grip,
      this.right,
      this.foot,
      ...(this.form === "phone" ? [this.tabs] : []),
      this.live,
    );
    VIEWS.forEach(([v, name]) => {
      if (v === "paper" && this.form !== "phone") return;
      const b = btn("tab", name, () => this.show(v));
      b.dataset.v = v;
      this.tabs.append(b);
    });
    app.replaceChildren(this.root);
    this.split();
    this.offs.push(
      on("paper", (p) => {
        if (p.id !== this.id) return;
        if (p.gone) {
          say("This paper was deleted.");
          return home(true);
        }
        const was = this.entry;
        this.entry = p;
        this.title.textContent = plainName(p.name);
        if (p.done !== was.done || p.stage !== was.stage || p.now !== was.now) this.news();
      }),
      on("again", () => this.news(true)),
    );
    this.look = () => {
      this.drawn = null;
      if (this.reading?.twin && this.page) (this.reading.show("layout"), this.stage.draw());
    };
    addEventListener("look", this.look);
    this.start();
  }
  end() {
    this.gone = true;
    clearTimeout(this.soon);
    clearTimeout(this.again);
    this.ahead?.pic.free();
    this.ahead = null;
    this.offs.forEach((f) => f());
    removeEventListener("look", this.look);
    this.clear();
    this.drop?.disconnect();
  }
  clear() {
    this.reading?.end();
    this.stage?.end();
    this.tool?.end();
    this.pic?.free();
    if (this.drawn) this.drawn.then((u) => u && URL.revokeObjectURL(u));
    this.drawn = this.reading = this.stage = this.tool = this.pic = this.page = null;
  }
  /* what the parts ask of this frame */
  wide() {
    return this.form === "wide";
  }
  beside() {
    return this.form !== "phone";
  }
  paper() {
    return this.beside() || this.view === "paper" || this.part > 0 || "word" in this.root.dataset;
  }
  get count() {
    return this.entry.count || 1;
  }

  /* ---- which page, and is it read yet */
  async start() {
    if (!this.n) {
      this.n = 1;
      if (this.entry.busy || this.entry.done < this.entry.count) {
        try {
          const d = await ask("/api/papers/" + this.id);
          this.entry = d;
          const ready = Object.keys(d.pages)
            .map(Number)
            .sort((a, b) => a - b);
          this.n = ready[0] ?? 1;
          this.none = !ready.length;
        } catch {}
        if (this.gone) return;
      }
    }
    this.n = clamp(this.n, 1, this.count);
    this.load();
  }
  address() {
    const h = `#/paper/${this.id}/${this.n}/${this.view}`;
    if (location.hash !== h) history.replaceState(history.state, "", h);
    this.app.dispatchEvent(new CustomEvent("moved"));
  }
  turn(n) {
    n = clamp(n, 1, this.count);
    if (n === this.n && this.page) return;
    if ("word" in this.root.dataset) this.shut();
    this.n = n;
    this.none = false;
    this.load();
  }
  async load() {
    const turn = (this.turning = {});
    this.address();
    this.drawPager();
    this.root.dataset.turning = "";
    const near = this.ahead?.n === this.n ? this.ahead : null;
    if (!near) this.ahead?.pic.free();
    this.ahead = null;
    let p, refused;
    try {
      p = (near && (await near.p)) || (await ask(`/api/papers/${this.id}/pages/${this.n}`));
    } catch (e) {
      refused = e;
    }
    if (this.gone || turn !== this.turning) return;
    delete this.root.dataset.turning;
    if (refused)
      return refused.code === 404
        ? (say(refused.message), this.home(true))
        : refused.lost && this.page
          ? 0
          : this.wait(refused);
    if (p.wait) return this.wait(null, p.reading);
    const pic = near?.pic ?? new Picture(this.id, this.n),
      waited = this.waiting;
    await pic.want(800);
    if (this.gone || turn !== this.turning) return pic.free();
    this.open(p, pic, waited);
    clearTimeout(this.soon);
    this.soon = setTimeout(() => this.fetchNext(), 500);
  }
  /* the next page is fetched while this one is looked at; only that one is kept */
  fetchNext() {
    const n = this.n + 1;
    if (this.gone || this.ahead || n > this.count || document.hidden) return;
    const pic = new Picture(this.id, n),
      p = this.tries
        .catch(() => 0)
        .then(() => ask(`/api/papers/${this.id}/pages/${n}`))
        .then(
          (v) => (v.wait ? null : (pic.want(800), v)),
          () => null,
        );
    this.ahead = { n, p, pic };
  }
  open(p, pic, waited) {
    this.clear();
    this.waiting = null;
    delete this.root.dataset.wait;
    delete this.root.dataset.failed;
    this.base = p;
    this.todo = [];
    this.page = new Page(p);
    this.pic = pic;
    const old = waited && this.stageEl.querySelector(".given");
    this.stageEl = this.fresh(this.stageEl);
    this.side = this.fresh(this.side);
    this.rail = this.fresh(this.rail);
    const st = (this.stage = new Stage(this.stageEl, this.page, pic, {
      line: (i) => {
        if (this.stage && i !== this.first) {
          moved = true;
          keepOnDevice("moved", 1);
        }
        this.railMark?.(i);
        this.footer();
        this.reading?.lit(i);
      },
      word: (w) => this.word(w),
      leave: (k) => {
        this.leave();
        this.stage.to(k);
      },
      paint: (s) => this.reading?.follow(s),
      rest: (i) => this.told(i),
      zoom: () => this.sharper(),
    }));
    st.off();
    st.off = st.hands(st.root, st.tap.bind(st), () => {
      if (this.reading) {
        this.reading.mine = false;
        this.reading.mid = null;
      }
    });
    st.u = this.first = this.page.start;
    this.reading = new Reading(this.side, this);
    this.tool = new WordTools(this.foot, this);
    if (old) {
      this.stageEl.append(old);
      old.classList.add("given-gone");
      setTimeout(() => old.remove(), calm() ? 0 : 220);
    }
    this.stageEl.dataset.dense = this.page.dense;
    this.side.dataset.dense = this.page.dense;
    this.drawRail();
    this.message();
    this.show(this.view, true);
    if (this.page.lines.length) setTimeout(() => !this.gone && this.stage === st && st.part(), waited ? 220 : 60);
    else st.draw();
    pic.ears.add(() => {
      if (this.view === "layout") this.reading?.twin?.fill();
      else if (this.reading?.view) this.reading.reread();
      this.stage?.draw();
    });
    setTimeout(() => this.pic === pic && pic.want(1600), 120);
    this.app.dispatchEvent(new CustomEvent("opened"));
  }
  fresh(e) {
    const n = e.cloneNode(false);
    n.removeAttribute("style");
    e.replaceWith(n);
    return n;
  }
  sharper() {
    const s = this.stage;
    if (s.s > s.fitS * 1.8 || (s.focus && s.page.p.width > 1600)) this.pic.want(2200);
  }

  /* ---- while it is read */
  async news(all) {
    this.drawPager();
    if (this.ledger?.isConnected) this.fillLedger(this.ledger);
    if (this.none || this.waiting) {
      if (this.none) {
        try {
          const d = await ask("/api/papers/" + this.id);
          if (this.gone) return;
          this.entry = d;
          const r = Object.keys(d.pages).map(Number);
          if (r.length) {
            this.n = Math.min(...r);
            this.none = false;
          }
        } catch {
          return;
        }
      }
      return this.load();
    }
    if (all && this.page && !this.todo.length) {
      try {
        const p = await ask(`/api/papers/${this.id}/pages/${this.n}`);
        if (
          !this.gone &&
          !p.wait &&
          this.page &&
          !this.todo.length &&
          JSON.stringify(p) !== JSON.stringify(this.base)
        ) {
          this.base = p;
          this.renew();
        }
      } catch {}
    }
  }
  wait(problem, reading) {
    // the original while there is nothing to compare yet
    if (this.waiting && this.waiting.n === this.n && !this.waiting.lost && !problem) {
      this.waiting.say(reading);
      return;
    }
    this.clear();
    this.waiting = null;
    this.root.dataset.wait = "";
    delete this.root.dataset.failed;
    this.strip.hidden = true;
    this.stageEl = this.fresh(this.stageEl);
    this.side = this.fresh(this.side);
    this.rail = this.fresh(this.rail);
    this.foot.replaceChildren();
    delete this.foot.dataset.tool;
    [...this.tabs.children].forEach((b) => b.setAttribute("aria-current", b.dataset.v === this.view));
    const failed = problem && !problem.lost,
      box = el("div", "waiting");
    this.stageEl.append(box);
    if (failed) {
      this.root.dataset.failed = "";
      box.append(
        el(
          "h2",
          "",
          this.count > 1 || this.entry.done ? "This page could not be opened" : "This paper could not be opened",
        ),
        el("p", "bad", problem.message),
        btn("second", "Delete this paper", () => this.remove()),
      );
      return;
    }
    if (problem) {
      box.append(el("p", "", "No connection to CaseOCR. This opens when there is."));
      this.waiting = { n: this.n, lost: true, say() {} };
      return;
    }
    if (this.none && this.entry.count > 1) {
      const led = el("div", "ledger"),
        words = el("div", "");
      box.append(led, words);
      const tell = () => {
        this.leaves(led, {});
        words.replaceChildren(el("h2", "", this.progress()), el("p", "", "You can close this; the reading goes on."));
      };
      tell();
      this.waiting = { n: this.n, say: tell };
      return;
    }
    const im = el("img", "given"),
      h = el("p", "given-say");
    im.alt = "The page as handed in";
    im.hidden = true;
    box.classList.add("waiting-page");
    box.append(im, h);
    const pic = (this.pic = new Picture(this.id, this.n, true));
    /* the server may not have opened the file yet: ask again until the picture is there */
    const show = async () => {
      clearTimeout(this.again);
      await pic.want(800);
      if (this.gone || pic.gone || this.pic !== pic) return;
      if (pic.img) {
        im.src = pic.src;
        im.hidden = false;
      } else {
        clearTimeout(this.again);
        this.again = setTimeout(show, 1000);
      }
    };
    const tell = (r) => {
      h.textContent =
        this.entry.stage === "opening"
          ? "Opening the file"
          : r
            ? this.count > 1
              ? `Reading page ${this.n}`
              : "Reading this page"
            : this.count > 1
              ? `Page ${this.n} is waiting to be read`
              : "This page is waiting to be read";
      if (!pic.img && this.entry.stage !== "opening") show();
      im.classList.toggle("given-dim", !r);
    };
    tell(reading);
    this.waiting = { n: this.n, say: tell };
  }
  progress() {
    const e = this.entry;
    return e.stage === "opening"
      ? "Opening the file"
      : e.stage === "reading"
        ? e.count > 1
          ? `Reading page ${e.now || e.done + 1} of ${e.count}`
          : "Reading this page"
        : "Waiting to be read";
  }
  drawPager() {
    if (this.count < 2) return this.pager.replaceChildren();
    const go = (d) => {
        const b = icoBtn(
          d < 0 ? "Page before" : "Next page",
          d < 0 ? "back" : "next",
          () => this.turn(this.n + d),
          "ico ico-slim",
        );
        b.disabled = this.n + d < 1 || this.n + d > this.count;
        return b;
      },
      mid = btn("text pages", `${this.n} of ${this.count}`, () => this.openLedger());
    mid.setAttribute("aria-label", `Page ${this.n} of ${this.count}. All pages`);
    this.pager.replaceChildren(go(-1), mid, go(1));
  }
  openLedger() {
    const box = (this.ledger = el("div", "sheet-in"));
    sheet("Pages", box);
    this.fillLedger(box);
  }
  async fillLedger(box) {
    let d;
    try {
      d = await ask("/api/papers/" + this.id);
    } catch (e) {
      return box.replaceChildren(el("p", "", e.message));
    }
    if (this.gone) return;
    const { pages, ...entry } = d;
    Object.assign(this.entry, entry);
    const led = el("div", "ledger"),
      R = Object.keys(pages)
        .map(Number)
        .sort((a, b) => a - b),
      inRow = R.every((v, i) => v === i + 1);
    this.leaves(led, pages);
    const ready =
      R.length === d.count
        ? ""
        : !R.length
          ? "You can close this; the reading goes on."
          : `${R.length === 1 ? `Page ${R[0]}` : inRow ? `Pages 1 to ${R.length}` : `${R.length} pages`} can be opened now. You can close this; the reading goes on.`;
    box.replaceChildren(
      led,
      ...(ready
        ? [el("b", "ledger-say", this.progress()), el("p", "soft", ready)]
        : [
            el(
              "p",
              "soft",
              d.unsure + d.unread ? "The red stroke means that there are words to check." : "No doubtful words left.",
            ),
          ]),
    );
  }
  leaves(led, pages) {
    led.replaceChildren(
      ...Array.from({ length: this.count }, (_, i) => {
        const n = i + 1,
          p = pages[n],
          b = btn("leaf-no", String(n), () => {
            b.closest("dialog")?.close();
            this.turn(n);
          }),
          s = p ? (p.status === "failed" ? "failed" : "read") : this.entry.now === n ? "now" : "wait";
        b.dataset.s = s;
        if (p && p.unsure + p.unread + (p.wrong || 0)) b.dataset.check = "";
        if (n === this.n && this.page) b.setAttribute("aria-current", "page");
        b.setAttribute(
          "aria-label",
          `Page ${n}, ${{ failed: "not read", read: counted(p?.unsure + p?.unread, p?.wrong) || "read", now: "being read", wait: "waiting" }[s]}`,
        );
        return b;
      }),
    );
  }

  /* ---- the bar between paper and reading */
  split() {
    const k = this.form === "wide" ? "split-wide" : "split-phone",
      v = parseFloat(onDevice(k));
    this.part =
      this.form === "lying"
        ? 0.5
        : isNaN(v)
          ? this.form === "wide"
            ? 0.55
            : 0.42
          : this.form === "wide"
            ? clamp(v, 0.4, 0.7)
            : v < 0.15
              ? 0
              : clamp(v, 0.26, 0.65);
    this.lay();
  }
  lay() {
    this.root.style.setProperty("--a", this.part * 100 + "fr");
    this.root.style.setProperty("--b", (1 - this.part) * 100 + "fr");
    this.root.toggleAttribute("data-away", this.form === "phone" && this.part === 0);
    this.grip.setAttribute("aria-valuenow", Math.round(this.part * 100));
  }
  makeGrip() {
    const g = el(
        "div",
        "grip",
        el("span", "grip-hold"),
        btn("text grip-back", "Show the paper", () => this.setPart(0.42), "low"),
      ),
      up = this.form === "phone";
    if (this.form === "lying") {
      g.hidden = true;
      return g;
    }
    g.tabIndex = 0;
    g.setAttribute("role", "separator");
    g.setAttribute("aria-orientation", up ? "horizontal" : "vertical");
    g.setAttribute("aria-label", "Room for the paper");
    g.setAttribute("aria-valuemin", up ? 0 : 40);
    g.setAttribute("aria-valuemax", up ? 65 : 70);
    let hold;
    g.onpointerdown = (e) => {
      if (e.target.closest("button")) return;
      g.setPointerCapture(e.pointerId);
      const a = this.box.getBoundingClientRect(),
        b = this.right.getBoundingClientRect();
      hold = up
        ? {
            from: Math.min(a.top || b.top - 28, b.top - 28),
            all: b.bottom - Math.min(a.height ? a.top : b.top - 28, b.top) - 28,
            d: 14,
          }
        : { from: a.left, all: innerWidth, d: 0 };
      g.dataset.on = "";
    };
    g.onpointermove = (e) => {
      if (!hold) return;
      let v = ((up ? e.clientY - hold.d : e.clientX) - hold.from) / hold.all;
      v = up ? clamp(v, 0, 0.65) : clamp(v, 0.4, 0.7);
      if (up && v < 0.26) v = v < 0.15 ? 0 : 0.26;
      /* less paper than this shows nothing: it is put away */ this.setPart(v);
    };
    g.onpointerup = g.onpointercancel = () => {
      hold = null;
      delete g.dataset.on;
    };
    g.onkeydown = (e) => {
      const d = { ArrowUp: -0.05, ArrowLeft: -0.05, ArrowDown: 0.05, ArrowRight: 0.05 }[e.key];
      if (!d) return;
      e.preventDefault();
      e.stopPropagation();
      const v = this.part + d;
      this.setPart(up ? (v < 0.26 && d < 0 ? 0 : clamp(v, 0.26, 0.65)) : clamp(v, 0.4, 0.7));
    };
    return g;
  }
  setPart(v) {
    const back = this.part === 0 && v > 0;
    this.part = v;
    this.lay();
    keepOnDevice(this.form === "wide" ? "split-wide" : "split-phone", v);
    if (this.reading?.laid && v > 0) (this.reading.laid.e.remove(), (this.reading.laid = null));
    if (back) this.stage?.draw();
  }

  /* ---- the ways to see it */
  show(v, first) {
    if (!first && v === this.view && this.page) return;
    if ("word" in this.root.dataset && !first) this.leave();
    this.view = v;
    this.address();
    this.root.dataset.view = v;
    [...this.tabs.children].forEach((b) => {
      b.setAttribute("aria-current", b.dataset.v === v);
      if (b.dataset.v === v) b.scrollIntoView?.({ block: "nearest", inline: "nearest" });
    });
    if (!this.page) return;
    if (v !== "paper") {
      this.eye();
      this.reading.show(v);
    }
    this.footer();
    this.stage.draw();
  }
  eye() {
    const st = this.stage,
      e = this.view === "layout" && this.beside() ? this.side.clientWidth : null;
    if (st.eye === e) return;
    st.eye = e;
    if (st.W) st.fit();
  }
  trace() {
    // what nobody read, for the clean copy: made once, beside the page's own work
    if (!this.pic?.img) return null;
    return (this.drawn ??= (async () => {
      try {
        const pg = this.page,
          own = this.pic;
        await own.want(1600);
        if (!own.img) return null;
        const { width: W, height: H } = pg.p,
          bitmap = await createImageBitmap(own.img),
          w = new Worker("/trace.worker.js"),
          wipe = pg.items.map((i) => {
            const m = i.tick ? (i.box[2] - i.box[0]) * 0.22 : i.unread ? 0 : (2 * W) / 1300,
              [a, b, c, d] = i.box;
            return [(a - m) / W, (b - m) / H, (c + m) / W, (d + m) / H];
          }),
          c = isDark() ? [180, 192, 255] : [38, 53, 138];
        const r = await new Promise((ok, no) => {
          w.onmessage = (e) => ok(e.data);
          w.onerror = no;
          w.postMessage(
            {
              bitmap,
              wipe,
              tables: pg.p.blocks
                .filter((b) => b.type === "table" && b.box)
                .map((b) => [b.box[0] / W, b.box[1] / H, b.box[2] / W, b.box[3] / H]),
              color: c,
            },
            [bitmap],
          );
          setTimeout(() => ok({}), 20000);
        });
        w.terminate();
        return r.blob ? URL.createObjectURL(r.blob) : null;
      } catch {
        return null;
      }
    })());
  }
  goTo(i, y) {
    const st = this.stage;
    if (this.beside()) st.pin(i, y - st.root.getBoundingClientRect().top - st.lay(i).h / 2);
    else {
      st.bias = null;
      this.reading.touched(i, y);
    }
    if (st.focus) this.leave();
    st.to(i);
  }
  drawRail() {
    const { page: pg, rail, stage } = this,
      H = pg.p.height,
      W = pg.p.width;
    if (!pg.lines.length) return rail.replaceChildren();
    const bars = pg.lines.map((l) => {
        const d = el("i");
        d.style.cssText = `top:${(l.c / H) * 100}%;left:${(l.x0 / W) * 100}%;width:${((l.x1 - l.x0) / W) * 100}%`;
        if (l.words.some((w) => pg.open(w))) d.dataset.doubt = "";
        return d;
      }),
      inner = el("div", "rail-page", ...bars);
    rail.replaceChildren(inner);
    this.railMark = (i) => bars.forEach((b, k) => b.toggleAttribute("data-on", k === i));
    this.railMark(stage.line);
    let goal;
    const go = (e) => {
      const b = inner.getBoundingClientRect(),
        y = clamp((e.clientY - b.top) / b.height, 0, 1) * H;
      let k = 0;
      pg.lines.forEach((l, i) => {
        if (Math.abs(l.c - y) < Math.abs(pg.lines[k].c - y)) k = i;
      });
      if (k === goal) return;
      goal = k;
      if (stage.focus) this.leave();
      this.reading.mine = false;
      stage.to(k, 140);
      if (e.pointerType === "touch") buzz();
    };
    rail.onpointerdown = (e) => {
      rail.setPointerCapture(e.pointerId);
      rail.dataset.hold = "";
      goal = stage.line;
      go(e);
    };
    rail.onpointermove = (e) => "hold" in rail.dataset && go(e);
    rail.onpointerup = rail.onpointercancel = () => delete rail.dataset.hold;
  }
  message() {
    const p = this.page.p,
      key = this.id + "/" + this.n,
      m = p.status === "doubtful" || (p.status === "empty" && this.page.lines.length) ? p.message : "";
    this.strip.hidden = !m || closed.has(key);
    if (m)
      this.strip.replaceChildren(
        el("span", "", m),
        icoBtn("Close", "x", () => {
          closed.add(key);
          this.strip.hidden = true;
        }),
      );
  }

  /* ---- the foot: where you are, and the way to the next word to check */
  footer() {
    const { foot, page: pg, stage: st } = this;
    if (!pg || !st) return;
    if (st.focus) return this.tool.draw();
    delete foot.dataset.tool;
    const p = pg.p;
    this.root.toggleAttribute("data-marking", !!this.marking);
    if (this.marking) {
      this.told_ = "";
      return foot.replaceChildren(
        el(
          "div",
          "foot-say",
          el("span", "where", "Touch every wrong word"),
          el("span", "left-over", p.wrong ? `${p.wrong} marked. Touch again to undo.` : "Nothing has to be typed."),
        ),
        btn("main", "Done", () => this.markMode(false), "ok"),
      );
    }
    if (!pg.lines.length) {
      const bad = p.status === "failed";
      return foot.replaceChildren(
        el(
          "div",
          "foot-say",
          el("span", "where" + (bad ? " bad" : ""), p.message || "Nothing written was found on this page."),
          bad ? null : el("span", "left-over", "If there is writing on it, a closer or brighter photo may help."),
        ),
        ...(bad ? [btn("second", "See it as handed in", () => this.handedIn())] : []),
      );
    }
    const n = pg.left,
      at = `Line ${st.line + 1} of ${pg.lines.length}`,
      where = moved || this.view !== "paper" ? at : "Slide the paper up, line by line",
      sum = counted(n, p.wrong) || (p.fixed ? "No doubtful words left" : "No doubtful words");
    if (this.told_ === [where, sum, !!n].join() && foot.children.length === 3 && foot.querySelector(".foot-say"))
      return;
    this.told_ = [where, sum, !!n].join();
    const say = el("div", "foot-say", el("span", "where", where), el("span", "left-over", sum)),
      old = foot.querySelector(":scope > .main"),
      label = n ? "Check" : "Download";
    if (old && old.dataset.l === label) return foot.firstChild.replaceWith(say);
    const b = n
      ? btn("main", label, () => this.check(), "glass")
      : btn("main", label, (e) => downloads(this, e.currentTarget), "down");
    b.dataset.l = label;
    const bad = btn("second", "Mark wrong", () => this.markMode(true));
    bad.dataset.needs = "";
    foot.replaceChildren(say, bad, b);
  }
  told(i) {
    this.reading?.lit(i);
    clearTimeout(this.ear);
    this.ear = setTimeout(() => {
      if (this.gone || !this.page || this.stage.focus) return;
      const l = this.page.lines[i];
      if (l)
        this.live.textContent =
          `Line ${i + 1}: ` +
          l.items
            .map((it) =>
              it.tick
                ? it.on == null
                  ? "tick not clear"
                  : it.on
                    ? "ticked"
                    : "not ticked"
                : it.words
                    .map((w) => {
                      const s = this.page.state(w);
                      if (s === "wrong") return (w.t || "not read") + ", marked as wrong";
                      return s === "unread" ? "not read" : s === "doubt" ? w.t + ", doubtful" : w.t;
                    })
                    .join(" "),
            )
            .join(", ");
    }, 350);
  }

  /* ---- one word */
  check() {
    const w = this.page.after(null, this.stage.line);
    w ? this.word(w) : say("No doubtful words left.");
  }
  word(w) {
    if (!w) return;
    if (this.marking) return this.mark(w);
    const st = this.stage;
    if (!("word" in this.root.dataset)) {
      this.root.dataset.word = "";
      if (!history.state?.word) history.pushState({ word: true }, "", location.href);
    }
    this.tool.shut();
    if (st.focus?.key === w.key) return;
    this.reading.mine = false;
    this.reading.mid = null;
    if (!this.beside()) st.bias = null;
    st.look(w);
    this.sharper();
    this.footer();
  }
  next(from) {
    const w = this.page.after(from, from?.it.line);
    if (w) return this.word(w);
    this.leave();
    if (!this.page.left) say("No doubtful words left.");
  }
  leave() {
    if (!("word" in this.root.dataset)) return;
    if (history.state?.word) {
      this.back_ = true;
      history.back();
    }
    this.shut();
  }
  shut() {
    delete this.root.dataset.word;
    this.tool?.shut();
    if (this.stage?.focus) this.stage.look(null);
    this.footer();
    this.stage?.draw();
  }
  /* the phone's own Back: from the word to the page. True when it was used */
  back() {
    if (this.back_) {
      this.back_ = false;
      if (this.page) this.address();
      return true;
    }
    if ("word" in this.root.dataset) {
      this.shut();
      return true;
    }
    return false;
  }

  /* ---- wrong, without typing: one touch marks, the next one takes it back */
  markMode(on) {
    this.marking = on;
    if (on) this.live.textContent = "Touch every wrong word. Nothing has to be typed.";
    this.footer();
  }
  mark(w) {
    const b = this.page.p.blocks[w.it.b],
      wrong = !this.page.bad(w);
    if (!wrong && b.wrong) return this.markAnswer(w.it.b, false);
    const word = w.w === undefined || w.it.wrong === true ? {} : { word: w.w };
    return this.send({ block: w.it.b, run: w.it.run, ...word, wrong });
  }
  markAnswer(block, wrong) {
    return this.send({ block, wrong });
  }

  /* ---- corrections: shown at once, kept on the server, put back if it did not take them */
  fix(w, text, as) {
    return this.send(
      { block: w.it.b, run: w.it.run, text, ...(as ? { as } : w.w === undefined ? {} : { word: w.w }) },
      w.key,
    );
  }
  send(op, drawn) {
    if (line.cut) {
      say("No connection. This was not kept.");
      return false;
    }
    this.todo.push(op);
    this.stage.drawn = drawn;
    this.renew();
    const page = this.base,
      path = `/api/papers/${this.id}/pages/${this.n}/fix`;
    this.tries = this.tries.then(async () => {
      try {
        const v = await ask(path, { method: "POST", json: op });
        if (this.base === page || this.base.n === v.page.n) this.base = v.page;
        this.todo = this.todo.filter((o) => o !== op);
        if (!this.todo.length && !this.gone && this.page && this.page.p.n === v.page.n) this.renew(true);
      } catch (e) {
        this.todo = this.todo.filter((o) => o !== op);
        if (this.gone || !this.page) return say("This was not kept. Try again.");
        if (this.page.p.n === page.n) this.renew();
        say(e.lost ? "No connection. This was not kept." : "This was not kept. Try again.");
      }
    });
    return true;
  }
  undo(w) {
    if (line.cut) return say("No connection. This was not done.");
    const n = this.n;
    this.tries = this.tries.then(async () => {
      try {
        const v = await ask(`/api/papers/${this.id}/pages/${n}/fix`, {
          method: "DELETE",
          json: { block: w.it.b, run: w.it.run, ...(w.w === undefined || w.unread ? {} : { word: w.w }) },
        });
        if (this.gone || this.n !== n) return;
        this.base = v.page;
        const focus = this.stage.focus;
        this.renew();
        if (focus && !this.stage.focus) {
          const back = this.page.words.find((x) => x.it.b === w.it.b && x.it.run === w.it.run);
          if (back) this.word(back);
          else this.shut();
        } else if (this.stage.focus) {
          this.stage.swap(() => {
            this.stage.draft = undefined;
            this.stage.letter = -1;
          });
          this.tool.draw();
        }
      } catch (e) {
        say(e.lost ? "No connection. This was not done." : e.message);
      }
    });
  }
  renew(quiet) {
    // the page again, with what is kept and what is still on its way
    const p = this.todo.reduce((p, o) => withFix(p, o), this.base),
      focus = this.stage.focus;
    if (quiet && JSON.stringify(p.blocks) === this.last) {
      this.page.p.fixed = p.fixed;
      this.page.p.wrong = p.wrong;
      this.page.p.unsure = p.unsure;
      this.page.p.unread = p.unread;
      return;
    }
    this.last = JSON.stringify(p.blocks);
    if (this.todo.length) p.fixed = Math.max(1, p.fixed);
    this.page = new Page(p);
    const { draft, letter } = this.stage;
    this.stage.swap(() => this.stage.reread(this.page));
    if (focus && this.stage.focus && !quiet) {
      this.stage.draft = undefined;
      this.stage.letter = -1;
    } else {
      this.stage.draft = draft;
      this.stage.letter = letter;
    }
    if (this.stage.u > this.page.lines.length - 1) this.stage.u = Math.max(0, this.page.lines.length - 1);
    this.stageEl.dataset.dense = this.side.dataset.dense = this.page.dense;
    this.reading.reread();
    this.drawRail();
    if (!this.tool.typing) this.footer();
    this.stage.draw();
  }

  /* ---- the three dots */
  more() {
    const list = el("div", "way-list"),
      d = sheet(
        plainName(this.entry.name),
        list,
        this.reader ? el("p", "sheet-say sheet-last", `Read by ${this.reader}`) : null,
      ),
      row = (t, fn, cls = "", needs) => {
        const b = way(t, "", () => {
          d.close();
          fn();
        });
        b.className += cls;
        if (needs) b.dataset.needs = "";
        list.append(b);
      };
    row("See it as handed in", () => this.handedIn());
    row("Change the name", () => this.rename(), "", 1);
    row(isDark() ? "Light" : "Dark", turnLook);
    row("Delete this paper", () => this.remove(), " way-doubt", 1);
  }
  get reader() {
    return this.page?.p.reader?.name || "";
  }
  async rename() {
    const v = await askName("Change the name", plainName(this.entry.name));
    if (!v || v === plainName(this.entry.name)) return;
    try {
      const r = await ask(`/api/papers/${this.id}/name`, { method: "POST", json: { name: v } });
      this.entry.name = r.name;
      this.title.textContent = plainName(r.name);
    } catch (e) {
      say(e.message);
    }
  }
  async remove() {
    if (!(await askDelete())) return;
    try {
      this.offs.splice(0).forEach((f) => f());
      await ask("/api/papers/" + this.id, { method: "DELETE" });
      this.home(true);
    } catch (e) {
      say(e.message);
    }
  }
  handedIn() {
    seen(this.id, this.n);
  }

  key(e) {
    const st = this.stage,
      k = e.key;
    if (k === "Escape" && this.marking) {
      e.preventDefault();
      return this.markMode(false);
    }
    if (k === "Escape" && "word" in this.root.dataset) {
      e.preventDefault();
      return this.leave();
    }
    if (k === "ArrowRight" || k === "ArrowLeft") {
      if (this.count > 1 && !st?.focus) {
        e.preventDefault();
        this.turn(this.n + (k === "ArrowRight" ? 1 : -1));
      }
      return;
    }
    if (!st || !this.page?.lines.length) return;
    if (k === "n") {
      const w = this.page.after(st.focus, st.line);
      w ? this.word(w) : say(this.page.p.fixed ? "No doubtful words left." : "No doubtful words on this page.");
    } else if (!st.focus && (k === "ArrowDown" || k === "ArrowUp")) {
      e.preventDefault();
      this.reading.mine = false;
      this.reading.mid = null;
      st.to(Math.round(st.aim ?? st.u) + (k === "ArrowDown" ? 1 : -1), 170);
    } else if (k === "+" || k === "=") st.near(st.s * 1.35);
    else if (k === "-") st.near(st.s / 1.35);
    else if (k === "0") st.near(st.fitS);
    else if (k === "Enter" && st.focus && !e.target.closest("button")) {
      e.preventDefault();
      this.foot.querySelector(".main")?.click();
    } else if (k === "Enter" && e.target.dataset?.host !== undefined) this.reading.enter(e.target);
  }
}

const counted = (n, bad) =>
  [n ? `${n}\u00a0to\u00a0check` : "", bad ? `${bad}\u00a0wrong` : ""].filter(Boolean).join(", ");

/* the page as handed in, over everything, to be drawn closer */
function seen(id, n) {
  const im = el("img", "handed"),
    box = el("div", "handed-box", im),
    d = el(
      "dialog",
      "handed-sheet",
      el(
        "header",
        "",
        btn("text", "Back", () => d.close(), "back"),
        el("b", "", "As handed in"),
      ),
      box,
    );
  im.alt = "The page as handed in";
  im.draggable = false;
  const pic = new Picture(id, n, true);
  d.onclose = () => {
    pic.free();
    d.remove();
  };
  document.body.append(d);
  d.showModal();
  let s = 1,
    x = 0,
    y = 0,
    fit = 1;
  const T = new Map();
  const draw = () => {
      const W = box.clientWidth,
        H = box.clientHeight,
        w = im.naturalWidth * fit * s,
        h = im.naturalHeight * fit * s;
      x = w <= W ? (W - w) / 2 : clamp(x, W - w, 0);
      y = h <= H ? (H - h) / 2 : clamp(y, H - h, 0);
      im.style.width = im.naturalWidth * fit + "px";
      im.style.transform = `translate(${x}px,${y}px) scale(${s})`;
    },
    load = () => {
      const old = im.naturalWidth * fit;
      im.src = pic.src;
      im.onload = () => {
        fit = Math.min(box.clientWidth / im.naturalWidth, box.clientHeight / im.naturalHeight);
        draw();
      };
      void old;
    },
    zoom = (k, cx, cy) => {
      const v = clamp(s * k, 1, 8);
      x = cx - ((cx - x) * v) / s;
      y = cy - ((cy - y) * v) / s;
      s = v;
      draw();
      if (s > 1.8) pic.want(2200);
    };
  pic.ears.add(load);
  pic.want(1600).then(() => {
    if (!pic.img && !pic.gone) box.append(el("p", "soft", "This picture could not be fetched."));
  });
  let last = 0;
  box.onpointerdown = (e) => {
    box.setPointerCapture(e.pointerId);
    T.set(e.pointerId, e);
    if (T.size === 1) {
      const t = performance.now(),
        r = box.getBoundingClientRect();
      if (t - last < 300) zoom(s > 1.2 ? 1 / s : 2.5, e.clientX - r.left, e.clientY - r.top);
      last = t;
    }
  };
  box.onpointermove = (e) => {
    const was = T.get(e.pointerId);
    if (!was) return;
    if (T.size === 1) {
      x += e.clientX - was.clientX;
      y += e.clientY - was.clientY;
      T.set(e.pointerId, e);
      if (Math.hypot(e.clientX - was.clientX, e.clientY - was.clientY) > 2) last = 0;
      return draw();
    }
    const o = [...T.values()].find((q) => q.pointerId !== e.pointerId),
      r = box.getBoundingClientRect(),
      a = Math.hypot(was.clientX - o.clientX, was.clientY - o.clientY),
      b = Math.hypot(e.clientX - o.clientX, e.clientY - o.clientY);
    T.set(e.pointerId, e);
    zoom(b / Math.max(1, a), (e.clientX + o.clientX) / 2 - r.left, (e.clientY + o.clientY) / 2 - r.top);
  };
  box.onpointerup = box.onpointercancel = (e) => T.delete(e.pointerId);
  box.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const r = box.getBoundingClientRect();
      if (e.ctrlKey || !e.shiftKey) zoom(Math.exp(-e.deltaY / 400), e.clientX - r.left, e.clientY - r.top);
    },
    { passive: false },
  );
  addEventListener("resize", draw, { once: true });
}
