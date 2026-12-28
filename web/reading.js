/* The reading beside the paper: Text, Fields, Tables, JSON (Layout is in layout.js). One rule: the side you touch stays where it is,
   the other comes to it; at rest the pink band is level on both. The band lies in the reading itself, behind the present line. */
import { el, btn, icoBtn, clamp, mix, calm, many, say, icon } from "./ui.js";
import { fieldNote, NOTE, wideOf } from "./model.js";
import { Twin } from "./layout.js";

export class Reading {
  constructor(side, desk) {
    Object.assign(this, { side, desk, mine: false, mid: null });
    const st = new AbortController(),
      o = { signal: st.signal, passive: true };
    this.stop = st;
    const hold = () => {
      if (this.twin) return;
      this.mine = true;
      clearTimeout(this.free);
    };
    side.addEventListener("wheel", hold, o);
    side.addEventListener("pointerdown", hold, o);
    side.addEventListener("touchmove", hold, o);
    side.addEventListener("scroll", () => this.scrolled(), o);
    const up = () => {
      this.free = setTimeout(() => {
        if (!this.moving) this.rest();
      }, 160);
    };
    side.addEventListener("pointerup", up, o);
    side.addEventListener(
      "pointercancel",
      () => {
        clearTimeout(this.free);
      },
      o,
    );
    side.addEventListener("click", (e) => this.clicked(e), { signal: st.signal });
    this.ro = new ResizeObserver(() => {
      this.measure();
      desk.stage?.draw();
    });
    this.ro.observe(side);
  }
  end() {
    this.gone = true;
    this.stop.abort();
    this.ro.disconnect();
    this.twin?.end();
    this.io?.disconnect();
    cancelAnimationFrame(this.glide);
  }

  /* ---- drawing */
  show(view) {
    const same = view === this.view,
      y = this.side.scrollTop;
    this.view = view;
    this.laid = null;
    this.twin?.end();
    this.twin = null;
    this.io?.disconnect();
    this.io = null;
    this.side.className = "side side-" + view;
    this.mine = false;
    cancelAnimationFrame(this.glide);
    if (view === "layout") {
      this.side.scrollTop = 0;
      this.twin = new Twin(this.side, this.desk);
      return;
    }
    this.band = el("div", "band");
    this.inn = el(
      "div",
      "side-in",
      this.band,
      { text: () => this.text(), fields: () => this.fields(), tables: () => this.tables(), json: () => this.json() }[
        view
      ](),
    );
    this.side.replaceChildren(this.inn);
    this.measure();
    if (same) this.side.scrollTop = y;
  }
  reread() {
    if (this.twin) return this.twin.reread();
    if (!this.view) return;
    const mine = this.mine;
    this.show(this.view);
    this.mine = mine;
  }
  get page() {
    return this.desk.page;
  }

  photo(w, tall = 30, room = 240) {
    // writing that was not read stays a piece of the paper inside the reading
    const [x0, y0, x1, y1] = w.it.box,
      m = Math.min(tall / (y1 - y0), room / (x1 - x0), 1.6),
      s = el(
        "span",
        "r r-photo",
        this.desk.pic.img && this.desk.pic.piece(x0, y0, x1 - x0, y1 - y0, this.page.p.width),
      );
    s.style.cssText = `width:${(x1 - x0) * m}px;height:${(y1 - y0) * m}px`;
    s.setAttribute("role", "img");
    s.setAttribute("aria-label", "not read");
    return s;
  }
  W(w) {
    const st = this.page.state(w),
      s = w.unread || w.as ? this.photo(w) : el("span", "r", w.t);
    s.dataset.state = w.as || (w.it.sign && w.unread) ? "sign" : st;
    if (w.as || (w.it.sign && w.unread)) s.setAttribute("aria-label", w.as === "nothing" ? "not writing" : "signature");
    s.dataset.key = w.key;
    if (w.it.line !== undefined) s.dataset.line = w.it.line;
    if (st === "doubt") s.title = "Doubtful";
    if (st === "wrong") s.title = "Marked as wrong";
    if (w.t.length > 22) s.dataset.long = "";
    return s;
  }
  words(its) {
    const f = document.createDocumentFragment();
    let first = true;
    for (const i of its) {
      if (i.as === "nothing") continue;
      const box = i.rtl ? el("bdi", "") : f;
      if (!first) f.append(" ");
      i.words.forEach((w, k) => {
        if (k) box.append(" ");
        box.append(this.W(w));
      });
      if (i.words.length) first = false;
      if (i.rtl) {
        box.dir = "rtl";
        f.append(box);
      }
    }
    return f;
  }
  tick(on) {
    const t = el("span", "t-tick in-line");
    t.dataset.on = String(on);
    t.setAttribute("role", "img");
    t.setAttribute("aria-label", on == null ? "Tick not clear" : on ? "Ticked" : "Not ticked");
    return t;
  }
  of(bi) {
    return this.page.items.filter((i) => i.b === bi);
  }
  row(tag, cls, ...kids) {
    const e = el(tag, cls, ...kids);
    e.dataset.host = "";
    if (e.querySelector("[data-key]")) e.tabIndex = 0;
    return e;
  } // one stop for the keyboard in each row
  none(a, b) {
    return el("div", "nothing", el("b", "", a), el("p", "", b));
  }
  answer(b, its) {
    const f = document.createDocumentFragment(),
      n = fieldNote(b),
      a = its.filter((i) => i.kind === "answer");
    if (n) f.append(el("em", "note", NOTE[n]));
    if (n === "signature")
      f.append(" ", ...a.flatMap((i) => (i.unread ? i.words.map((w) => this.W(w)) : [this.sign(i)])));
    else if (!n || n === "unclear") f.append(this.words(a));
    (b.options || []).forEach((o, oi) =>
      f.append(" ", el("span", "choice", this.tick(o.on), this.words(its.filter((i) => i.option === oi && !i.tick)))),
    );
    return f;
  }
  sign(i) {
    const s = this.photo({ it: i }, 34);
    s.dataset.key = i.words[0]?.key ?? "";
    s.dataset.line = i.line;
    s.dataset.state = "sign";
    s.setAttribute("aria-label", "signature");
    return s;
  }
  question(bi, its) {
    const q = its.filter((i) => i.kind === "number" || i.kind === "label"),
      small = its.filter((i) => i.kind === "second");
    return [this.words(q), small.length ? el("small", "", this.words(small)) : null];
  }

  text() {
    const d = el("div", "running"),
      pg = this.page,
      between = this.between,
      sw = btn("text between", "Paper between the lines", () => {
        this.between = !this.between;
        this.show("text");
        this.desk.stage.draw();
      });
    sw.setAttribute("aria-pressed", !!between);
    d.append(el("div", "side-top", sw));
    if (between) return this.lines(d);
    pg.p.blocks.forEach((b, bi) => {
      const its = this.of(bi);
      if (b.type === "table") return d.append(this.table(b, bi));
      if (b.type === "picture") return d.append(el("p", "", el("em", "note", "Picture")));
      if (its.every((i) => i.as === "nothing") && b.type !== "field") return;
      if (b.type === "field") {
        const [q, small] = this.question(bi, its),
          p = this.row(
            "p",
            "line-field",
            el("span", "q", q, small && " ", small),
            " ",
            el("span", "a", this.answer(b, its)),
          );
        return d.append(p);
      }
      d.append(
        this.row(
          b.type === "heading" ? "h3" : "p",
          b.type === "item" ? "item" : b.type === "margin" ? "margin" : "",
          this.words(its),
        ),
      );
    });
    this.end_(d);
    return d;
  }
  end_(d) {
    const p = this.page.p,
      n = this.page.left,
      { desk } = this,
      next = desk.n < desk.count;
    if (!p.words && !p.unread) {
      d.append(this.none(p.message || "Nothing written was found on this page.", ""));
      if (!next) return;
    }
    d.append(
      el(
        "div",
        "text-end",
        !p.words && !p.unread
          ? null
          : el(
              "p",
              "",
              n
                ? `${n} to check, ${many(p.words, "word", "words")} on this page.`
                : `No doubtful words${p.fixed ? " left" : ""}, ${many(p.words, "word", "words")} on this page.`,
            ),
        n ? btn("text", "Go through them", () => desk.check(), "glass") : null,
        next ? btn("text", "Next page", () => desk.turn(desk.n + 1), "next") : null,
      ),
    );
  }
  /* every line with its own piece of paper above it; the pieces are cut only when they come near the screen */
  lines(d) {
    const pg = this.page,
      max = Math.min(this.side.clientWidth - 36, 760),
      seen = new Set();
    this.io = new IntersectionObserver(
      (L) =>
        L.forEach((e) => {
          if (!e.isIntersecting || !this.desk.pic.img) return;
          this.io.unobserve(e.target);
          e.target.append(this.desk.pic.piece(...e.target.cut, pg.p.width));
        }),
      { root: this.side, rootMargin: "400px" },
    );
    /* a long line is cut between words, so that its ink stays large enough to read: each part lies over its own words */
    const parts = (its) => {
      const W = its.flatMap((i) =>
          i.tick ? [{ i, a: i.box[0], b: i.box[2] }] : i.words.map((w) => ({ i, w, a: w.a, b: w.b })),
        ),
        a = Math.min(...W.map((w) => w.a)),
        far = Math.max(...W.map((w) => w.b)) - a,
        n = Math.ceil((far * 16) / (pg.mh * 0.9) / max);
      if (n < 2 || W.some((w) => w.i.rtl)) return [its];
      const out = [[]];
      let from = a;
      for (const w of W) {
        if (out.at(-1).length && w.b - from > (far / n) * 1.12) {
          out.push([]);
          from = w.a;
        }
        out.at(-1).push(w);
      }
      return out.map((P) => {
        const N = [];
        for (const p of P) {
          const l = N.at(-1);
          if (p.w && l?.of === p.i) {
            l.words.push(p.w);
            l.box = [Math.min(l.box[0], p.a), l.box[1], Math.max(l.box[2], p.b), l.box[3]];
          } else N.push(p.w ? { ...p.i, of: p.i, words: [p.w], box: [p.a, p.i.box[1], p.b, p.i.box[3]] } : p.i);
        }
        return N;
      });
    };
    const add = (all, cls) => {
      all = all.filter((i) => i.words.length || i.tick);
      if (all.length) parts(all).forEach((its) => part(its, cls));
    };
    const part = (its, cls) => {
      const v = its.map((i) => i.box),
        x0 = Math.min(...v.map((b) => b[0])),
        x1 = Math.max(...v.map((b) => b[2])),
        y0 = Math.min(...v.map((b) => b[1])),
        y1 = Math.max(...v.map((b) => b[3])),
        pad = (y1 - y0) * 0.14,
        m = Math.min(26 / (pg.mh * 0.9), max / (x1 - x0 + 12), 90 / (y1 - y0)),
        cut = el("div", "cut");
      cut.cut = [x0 - 6, y0 - pad, x1 - x0 + 12, y1 - y0 + 2 * pad];
      cut.style.cssText = `width:${cut.cut[2] * m}px;height:${cut.cut[3] * m}px`;
      const line = el("div", "said");
      its.forEach((i, k) => {
        if (k) line.append(" ");
        if (i.cell !== undefined && k && its[k - 1].cell !== i.cell) line.append(el("i", "cell-gap"));
        i.tick ? line.append(this.tick(i.on)) : line.append(this.words([i]));
      });
      d.append(this.row("div", "pair " + cls, cut, line));
      this.io.observe(cut);
    };
    pg.p.blocks.forEach((b, bi) => {
      const its = this.of(bi).filter((i) => i.line !== undefined),
        L = [];
      for (const i of its) {
        const l = L.find((l) => l.line === i.line);
        l ? l.its.push(i) : L.push({ line: i.line, its: [i] });
      }
      L.forEach((l) =>
        add(
          l.its.sort((a, b) => a.box[0] - b.box[0]),
          b.type === "heading" ? "pair-head" : "",
        ),
      );
    });
    this.end_(d);
    return d;
  }
  fields() {
    const d = el("div", "fields");
    this.page.p.blocks.forEach((b, bi) => {
      if (b.type !== "field") return;
      const its = this.of(bi),
        a = el("div", "a", this.answer(b, its));
      if (b.options?.length) a.classList.add("a-choices");
      const bad = icoBtn(b.wrong ? "Marked as wrong. Take the mark away" : "This answer is wrong", "x", () => {
        this.desk.markAnswer(bi, !b.wrong);
        this.side.querySelector(`[data-answer="${bi}"]`)?.focus({ preventScroll: true });
      });
      bad.classList.add("is-wrong");
      bad.dataset.needs = "";
      bad.dataset.answer = bi;
      bad.setAttribute("aria-pressed", !!b.wrong);
      const row = this.row("div", "field", el("div", "q", ...this.question(bi, its)), a, bad);
      if (b.wrong) row.dataset.wrong = "";
      d.append(row);
    });
    return d.children.length ? d : this.none("No fields on this page", "Look under Text.");
  }
  table(b, bi, its = this.of(bi)) {
    const head = b.head || 0,
      t = el("table"),
      numeric = [],
      slim = this.desk.form === "phone" && innerWidth < 600,
      room = slim ? 9 : 15,
      W = this.side.clientWidth - (slim ? 16 : 24),
      need = Array(b.n_cols).fill(20),
      least = Array(b.n_cols).fill(20),
      px = this.desk.wide() ? 16 : 15,
      line = (r) => r.map((i) => i.words.map((w) => w.t).join(" ")).join(" ");
    const parts = (c) => {
      const mine = its.filter((i) => i.cell === c),
        cuts = new Set(b.cells[c].breaks || []),
        out = [];
      mine.forEach((i, k) => {
        if (!k || cuts.has(k)) out.push([]);
        out.at(-1).push(i);
      });
      return out;
    };
    for (let c = 0; c < b.n_cols; c++) {
      const v = b.cells
        .filter((x) => x.col === c && x.row >= head && x.cols <= 1 && x.runs.length)
        .map((x) => x.runs.map((r) => r.text).join(" "));
      numeric[c] = v.length && v.filter((s) => /^[\d.,\s%()+-]+$/.test(s)).length > v.length * 0.6;
    }
    b.cells.forEach((c, ci) => {
      if (c.cols > 1) return;
      const bold = c.row < head;
      for (const l of parts(ci)) {
        const s = line(l);
        need[c.col] = Math.max(
          need[c.col],
          (bold ? Math.max(...s.split(" ").map((q) => wideOf(q, px, 1))) : wideOf(s, px)) + room,
        );
        least[c.col] = Math.max(least[c.col], ...s.split(" ").map((q) => wideOf(q, px, bold) + room));
      }
    });
    const wrap = new Set(),
      full = {};
    while (need.reduce((s, v) => s + v, 0) > W) {
      let k = -1;
      need.forEach((v, c) => {
        if (!wrap.has(c) && !numeric[c] && v > least[c] + 4 && (k < 0 || v > need[k])) k = c;
      });
      if (k < 0) break;
      const over = need.reduce((s, v) => s + v, 0) - W;
      full[k] = need[k];
      need[k] = Math.max(least[k], need[k] - over);
      wrap.add(k);
    }
    if (need.reduce((s, v) => s + v, 0) > W + 2)
      for (const k of wrap) need[k] = Math.max(need[k], Math.min(full[k], 168)); // it slides sideways in any case: then long writing gets room to be read
    for (let r = 0; r < b.n_rows; r++) {
      const tr = el("tr");
      b.cells.forEach((c, ci) => {
        if (c.row !== r) return;
        const td = el(r < head ? "th" : "td");
        parts(ci).forEach((l, k) => {
          if (k) td.append(el("br"));
          td.append(this.words(l));
        });
        if (c.cols > 1) td.colSpan = c.cols;
        if (c.rows > 1) td.rowSpan = c.rows;
        if (numeric[c.col] && c.cols <= 1) td.classList.add("num");
        if (wrap.has(c.col)) {
          td.classList.add("wrap");
          if (c.cols <= 1) td.style.minWidth = need[c.col] + "px";
        }
        if (c.col === 0) td.classList.add("first");
        tr.append(td);
      });
      tr.dataset.host = "";
      if (tr.querySelector("[data-key]")) tr.tabIndex = 0;
      t.append(tr);
    }
    const copy = btn("text", "Copy table", () => {
      const G = Array.from({ length: b.n_rows }, () => Array(b.n_cols).fill(""));
      b.cells.forEach((c, ci) => {
        G[c.row][c.col] = parts(ci)
          .map((l) => l.map((i) => (i.unread ? "[not read]" : i.words.map((w) => w.t).join(" "))).join(" "))
          .join(" ");
      });
      put(G.map((r) => r.join("\t")).join("\n"));
    });
    const box = el("div", "table-box", t);
    if (need.reduce((s, v) => s + v, 0) > W + 2) box.classList.add("table-slides");
    return el(
      "div",
      "table-part",
      el(
        "div",
        "table-say",
        el("span", "", `${many(b.n_rows - head, "row", "rows")}, ${many(b.n_cols, "column", "columns")}`),
        copy,
      ),
      box,
    );
  }
  /* lines outside a table that end in an amount, as a receipt has them: set in columns, each word still its own */
  amounts({ cols, rows }) {
    const its = [],
      cells = cols.map((t, col) => {
        its.push({ cell: col, words: [{ t, c: 1, key: "", it: {} }] });
        return { row: 0, col, rows: 1, cols: 1, runs: [{ text: t }] };
      });
    rows.forEach((r, y) =>
      r.forEach((c, col) => {
        const cell = cells.length,
          runs = c.map(([b, run, x, z]) => {
            const i = this.page.items.find((i) => i.b === b && i.run === run && !i.tick),
              words = i.words.filter((w) => w.w === undefined || (w.w >= x && w.w < z));
            its.push({ ...i, cell, words });
            return {
              text: words
                .map((w) => w.t)
                .join(" ")
                .replace(/^[*#=]/, ""),
            };
          });
        cells.push({ row: y + 1, col, rows: 1, cols: 1, runs });
      }),
    );
    return el(
      "div",
      "",
      el("p", "table-why", "Lines that end in an amount, set in columns."),
      this.table({ n_rows: rows.length + 1, n_cols: cols.length, head: 1, cells }, -1, its),
    );
  }
  tables() {
    const d = el("div", "tables");
    this.page.p.blocks.forEach((b, bi) => {
      if (b.type === "table" && b.n_rows) d.append(this.table(b, bi));
    });
    if (this.page.p.amounts) d.append(this.amounts(this.page.p.amounts));
    return d.children.length ? d : this.none("No tables on this page", "Look under Fields or Text.");
  }
  json() {
    // as the server gives it, one line for each run
    const p = this.page.p,
      pre = el("div", "pre"),
      J = JSON.stringify,
      lineOf = new Map(this.page.items.filter((i) => !i.tick).map((i) => [i.b + "." + i.run, i])),
      at = (s, d, i) => {
        const l = el("div", "j", " ".repeat(d) + s);
        if (i?.line !== undefined && i.words.length) {
          l.dataset.line = i.line;
          l.dataset.key = i.words[0].key;
        }
        pre.append(l);
      };
    const isRun = (v) => v && typeof v === "object" && "words" in v && "box" in v,
      walk = (v, d, name, last, b) => {
        const n = name === null ? "" : J(name) + ": ",
          c = last ? "" : ",";
        if (isRun(v)) return at(n + J(v) + c, d, lineOf.get(b + "." + v.run));
        if (
          v === null ||
          typeof v !== "object" ||
          (Array.isArray(v) && (!v.length || typeof v[0] !== "object")) ||
          !Object.keys(v).length
        )
          return at(n + J(v) + c, d);
        const arr = Array.isArray(v),
          E = Object.entries(v);
        at(n + (arr ? "[" : "{"), d);
        E.forEach(([k, x], i) => walk(x, d + 1, arr ? null : k, i === E.length - 1, name === "blocks" && arr ? i : b));
        at((arr ? "]" : "}") + c, d);
      };
    walk(p, 0, null, true);
    return el(
      "div",
      "json",
      el(
        "div",
        "side-top",
        btn("text", "Copy", () => put(J(p, null, 1))),
      ),
      pre,
    );
  }

  /* ---- level with the paper */
  measure() {
    // the middle of each line in this reading, in its own scroll
    if (this.twin || !this.inn || !this.side.clientHeight) return;
    const base = this.inn.getBoundingClientRect().top,
      L = this.page.lines,
      c = Array(L.length).fill(null);
    this.H = this.side.clientHeight;
    this.inn.style.paddingBottom = Math.round(this.H * 0.62) + "px";
    this.side.querySelectorAll("[data-line]").forEach((e) => {
      const i = +e.dataset.line;
      if (c[i] !== null) return;
      const r = e.getClientRects()[0];
      if (r) c[i] = { y: r.top + r.height / 2 - base, h: r.height };
    });
    this.own = c.map((v) => v !== null);
    let last = -1;
    c.forEach((v, i) => {
      if (v === null) return;
      for (let k = last + 1; k < i; k++)
        c[k] = last < 0 ? { ...v } : { y: mix(c[last].y, v.y, (k - last) / (i - last)), h: v.h };
      last = i;
    });
    if (last < 0) this.c = null;
    else {
      for (let k = last + 1; k < L.length; k++) c[k] = { ...c[last] };
      this.c = c;
    }
    this.lit(this.desk.stage?.line);
  }
  offset() {
    return this.side.getBoundingClientRect().top - this.desk.stage.root.getBoundingClientRect().top;
  }
  target(st, u) {
    // where the band's middle stands on this side
    if (this.desk.beside()) return st.top ? st.top.Y + st.top.h / 2 - this.offset() : this.H * 0.35;
    const b = this.mid;
    return this.H * 0.35 + (b ? b.y * Math.max(0, 1 - Math.abs(u - b.i) / 5) : 0);
  }
  follow(st) {
    if (this.twin) return this.twin.follow(st);
    if (!this.c || !this.H || !st.page.lines.length) {
      if (this.band) this.band.hidden = true;
      return;
    }
    const u = clamp(st.u, 0, this.c.length - 1),
      i = Math.floor(u),
      j = Math.min(i + 1, this.c.length - 1),
      p = u - i,
      y = mix(this.c[i].y, this.c[j].y, p),
      h = this.desk.beside() && !st.focus ? Math.max(st.top?.h ?? 0, 8) : mix(this.c[i].h, this.c[j].h, p) + 14;
    this.band.hidden = false;
    this.band.style.transform = `translateY(${y - h / 2}px)`;
    this.band.style.height = h + "px";
    this.band.style.opacity = this.own[Math.round(u)] ? st.open : 0;
    if (this.mine) return;
    const to = y - this.target(st, u);
    if (Math.abs(to - this.side.scrollTop) > 0.4) {
      this.sent = performance.now();
      this.side.scrollTop = to;
    }
  }
  lit(i) {
    if (this.twin || !this.inn) return;
    this.inn.querySelectorAll("[data-lit]").forEach((e) => delete e.dataset.lit);
    if (i !== undefined) this.inn.querySelectorAll(`[data-line="${i}"]`).forEach((e) => (e.dataset.lit = ""));
  }
  scrolled() {
    // the reading was moved by hand: the line nearest to the band becomes the present one, and the paper follows
    if (!this.mine || this.twin || !this.c || this.gone || this.gliding) return;
    this.moving = true;
    clearTimeout(this.calm);
    this.calm = setTimeout(() => {
      this.moving = false;
      this.rest();
    }, 170);
    const st = this.desk.stage;
    if (!st || st.focus) return;
    if (!this.desk.paper()) return;
    const y = this.side.scrollTop,
      top = y <= 1,
      end = y >= this.side.scrollHeight - this.H - 1,
      now = st.line,
      over = this.c[now].y - this.target(st, now) - y;
    if ((top && over <= 0) || (end && over >= 0)) return;
    const beside = this.desk.beside(),
      mid = (k) => (beside ? st.at(k, st.lay(k).h) + st.lay(k).h / 2 - this.offset() : this.H * 0.35);
    let best = now,
      d = 1e9;
    this.c.forEach((c, k) => {
      if (!this.own[k]) return;
      const v = Math.abs(c.y - mid(k) - y);
      if (v < d) {
        d = v;
        best = k;
      }
    });
    st.bias = null;
    this.mid = null;
    if (best !== (st.aim ?? st.line)) st.to(best, 190);
  }
  rest() {
    // the last short glide until both are level
    if (!this.mine || this.gone || this.moving) return;
    const st = this.desk.stage;
    if (!this.desk.paper() || !this.c || !st) {
      this.mine = false;
      return;
    }
    if (st.aim !== undefined) {
      this.free = setTimeout(() => this.rest(), 60);
      return;
    }
    const u = st.line,
      to = clamp(this.c[u].y - this.target(st, u), 0, this.side.scrollHeight - this.H),
      a = this.side.scrollTop,
      t0 = performance.now(),
      ms = calm() ? 0 : 200;
    this.gliding = true;
    const go = (t) => {
      if (this.gone) return;
      const p = ms ? clamp((t - t0) / ms, 0, 1) : 1;
      this.side.scrollTop = mix(a, to, 1 - (1 - p) ** 3);
      if (p < 1) this.glide = requestAnimationFrame(go);
      else {
        this.mine = false;
        this.gliding = false;
        st.draw();
      }
    };
    this.glide = requestAnimationFrame(go);
  }
  /* a word was touched here: this side stays, the paper opens at the same height */
  clicked(e) {
    if (this.twin || String(getSelection()).length > 1) return;
    const t = e.target.closest("[data-key]");
    if (!t || !t.dataset.key) return;
    const w = this.page.find(t.dataset.key);
    if (!w) return;
    if (this.desk.marking) return this.desk.mark(w);
    const { desk } = this,
      st = desk.stage,
      i = w.it.line;
    if (!desk.paper()) return this.lay(t, w);
    if (i === st.line && st.aim === undefined && this.view !== "json") return desk.word(w);
    const r = t.getClientRects()[0],
      y = r.top + r.height / 2;
    clearTimeout(this.free);
    this.mine = true;
    desk.goTo(i, y);
  }
  touched(i, y) {
    this.mid = { i, y: y - this.side.getBoundingClientRect().top - this.H * 0.35 };
  } // on a phone the band comes to the row, not the row to the band
  /* the paper is put away: its piece is laid in under the line you touch */
  lay(t, w) {
    const old = this.laid;
    old?.e.remove();
    this.laid = null;
    if (old?.key === w.key) return;
    const host = t.closest("[data-host]") ?? t.closest(".j") ?? t.parentElement,
      pg = this.page,
      b = w.it.box,
      max = Math.min(this.side.clientWidth - 40, 640),
      pad = (b[3] - b[1]) * 0.14,
      m = Math.min(34 / ((b[3] - b[1]) * 0.9), 4),
      room = Math.min(max / m, pg.p.width),
      sx = clamp((w.a + w.b) / 2 - room / 2, 0, pg.p.width - room),
      cut = el("div", "laid", this.desk.pic.piece(sx, b[1] - pad, room, b[3] - b[1] + 2 * pad, pg.p.width));
    cut.style.cssText = `width:${room * m}px;height:${(b[3] - b[1] + 2 * pad) * m}px`;
    const st = pg.state(w),
      mark = el("i", "under");
    mark.dataset.state = st || "read";
    mark.style.cssText = `left:${(w.a - sx) * m}px;bottom:0;width:${(w.b - w.a) * m}px`;
    cut.append(mark);
    const box = el(
      "div",
      "laid-box",
      cut,
      el(
        "div",
        "laid-do",
        el(
          "span",
          "",
          { doubt: "Doubtful", unread: "Not read", ok: "Checked by you", wrong: "Marked as wrong", "": "Read" }[st],
        ),
        btn("text", "Check this word", () => this.desk.word(w), "glass"),
      ),
    );
    if (host.tagName === "TR") {
      const td = el("td", "", box),
        tr = el("tr", "laid-row", td);
      td.colSpan = 99;
      host.after(tr);
      this.laid = { key: w.key, e: tr };
    } else {
      host.after(box);
      this.laid = { key: w.key, e: box };
    }
    this.desk.stage.u = w.it.line;
    this.desk.stage.bias = null;
    this.lit(w.it.line);
    this.measure();
    this.follow(this.desk.stage);
  }
  /* Enter on a row: its first doubtful word, or its first word */
  enter(host) {
    const W = [...host.querySelectorAll("[data-key]")].map((e) => this.page.find(e.dataset.key)).filter(Boolean),
      w = W.find((w) => this.page.open(w)) ?? W[0];
    if (w) this.desk.word(w);
  }
}
export function put(text) {
  const done = () => say("Copied."),
    no = () => say("It could not be copied.");
  if (navigator.clipboard?.writeText) return navigator.clipboard.writeText(text).then(done, no);
  no();
}
