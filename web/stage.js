/* The paper opens at the line being checked and the reading lies in the gap, right under its own ink.
   Three pieces of one sheet: the part above (top), the part below (low) and, between two lines, the strip that travels from below to
   above and leaves its reading behind. u is the line under check; between two lines it is a fraction. */
import { el, clamp, mix, median, calm } from "./ui.js";
import { AS, wideOf, tallOf, settle, family } from "./model.js";
const SOFT = new Set(["label", "second", "number", "option"]);

export const buzz = () => navigator.userActivation?.hasBeenActive && navigator.vibrate?.(5);

export class Stage {
  constructor(root, page, pic, on = {}) {
    Object.assign(this, {
      root,
      page,
      pic,
      on,
      u: 0,
      open: 0,
      s: 1,
      tx: 0,
      extra: 0,
      focus: null,
      letter: -1,
      draft: undefined,
      cache: new Map(),
      sets: new Map(),
      rev: 0,
      bias: null,
      eye: null,
    });
    root.classList.add("stage");
    root.replaceChildren();
    root.tabIndex = 0;
    root.setAttribute("role", "group");
    this.slip = el("div", "slip");
    this.sa = el("div", "slip-side");
    this.sb = el("div", "slip-side");
    this.slip.append(this.sa, this.sb);
    this.leaves = ["top", "strip", "low"].map((k) => {
      const l = el("div", "leaf leaf-" + k),
        c = el("div", "sheet");
      c.style.cssText = `width:${page.p.width}px;height:${page.p.height}px`;
      l.append(c);
      l.c = c;
      return l;
    });
    this.marks = el("div", "marks");
    this.lipA = el("div", "lip lip-a");
    this.lipB = el("div", "lip lip-b");
    root.append(this.slip, ...this.leaves, this.lipA, this.lipB, this.marks);
    this.off = this.hands(root, this.tap.bind(this));
    this.show = this.show.bind(this);
    pic.ears.add(this.show);
    if (pic.img) this.show();
    this.ro = new ResizeObserver(() => {
      if (!root.clientWidth || !root.clientHeight) return;
      const w = this.W;
      if (w !== this.lastW) this.fit();
      this.lastW = w;
      this.sets.clear();
      this.cache.clear();
      this.draw();
    });
    this.ro.observe(root);
  }
  end() {
    this.gone = true;
    this.ro.disconnect();
    this.off();
    this.pic.ears.delete(this.show);
    cancelAnimationFrame(this.fly);
    cancelAnimationFrame(this.raf);
  }
  get W() {
    return this.root.clientWidth;
  }
  get H() {
    return this.root.clientHeight;
  }
  get line() {
    return clamp(Math.round(this.u), 0, Math.max(0, this.page.lines.length - 1));
  }
  get phone() {
    return this.W < 620;
  }

  /* a new picture of the page: exchanged only when all three pieces have it ready */
  async show() {
    const { p } = this.page,
      L = this.leaves.map(() => {
        const i = new Image();
        i.alt = "";
        i.draggable = false;
        i.decoding = "sync";
        i.src = this.pic.src;
        i.style.cssText = `width:${p.width}px;height:${p.height}px`;
        return i;
      });
    await Promise.all(L.map((i) => i.decode().catch(() => {})));
    if (this.gone) return;
    this.leaves.forEach((l, k) => l.c.replaceChildren(L[k]));
    this.stale();
  }
  stale() {
    this.rev++;
    this.cache.clear();
    this.marks.key = "";
    this.draw();
  }
  /* the same page, corrected */
  reread(page) {
    this.page = page;
    this.sets.clear();
    if (this.focus) this.focus = page.find(this.focus.key) ?? null;
    this.stale();
  }

  /* ---- camera. eye: the width the page must fit in when the other side shares the camera and is narrower */
  fit() {
    const g = this.page,
      W = Math.min(this.W, this.eye ?? 1e9),
      pw = g.p.width;
    if (!g.lines.length) return this.bare();
    const pad = 14 / Math.max(0.2, W / pw),
      a = Math.max(0, g.x0 - pad),
      b = Math.min(pw, g.x1 + pad),
      s = Math.min(W / (b - a), (this.phone ? 17 : 19) / g.mh);
    this.fitS = this.s = s;
    this.tx = (this.W - (a + b) * s) / 2;
    this.cache.clear();
    this.sets.clear();
  }
  hold() {
    const g = this.page,
      W = this.W,
      w = g.p.width * this.s,
      gap = Math.max(0, (W - Math.min(W, this.eye ?? 1e9)) / 2);
    if (this.s <= this.fitS * 1.02) {
      this.tx = (W - (g.x0 + g.x1) * this.s) / 2;
      return;
    }
    this.tx = clamp(this.tx, W - gap - w - 8, gap + 8);
  }
  zoom(k, cx = this.W / 2) {
    const s = clamp(this.s * k, this.fitS * 0.55, this.fitS * 6);
    this.tx = cx - ((cx - this.tx) * s) / this.s;
    this.s = s;
    this.hold();
    this.on.zoom?.(this);
    this.draw();
  }
  /* zoom to a size in a quarter of a second */
  near(k, cx = this.W / 2) {
    const a = this.s,
      t0 = performance.now(),
      go = (t) => {
        const p = calm() ? 1 : clamp((t - t0) / 260, 0, 1),
          e = 1 - (1 - p) ** 3;
        this.zoom(mix(a, k, e) / this.s, cx);
        if (p < 1 && !this.gone) requestAnimationFrame(go);
      };
    requestAnimationFrame(go);
  }

  /* ---- what lies in the gap */
  lay(i) {
    const key = [i, this.s.toFixed(3), Math.round(this.tx / 3), this.focus?.key, this.letter, this.draft].join("|");
    let r = this.cache.get(key);
    if (r) return r;
    const l = this.page.lines[i],
      near = !l.cut && this.s * (l.table === null ? l.mh : this.table(l.table).mh) >= 13;
    r =
      this.focus?.it.line === i
        ? this.layWord(l, this.focus)
        : l.table !== null
          ? this.layRow(l, this.table(l.table))
          : near
            ? this.layDirect(l)
            : this.layClose(l);
    if (this.cache.size > 40) this.cache.clear();
    this.cache.set(key, r);
    return r;
  }
  tall(l) {
    return (l.tall ??=
      median(
        l.items
          .filter((i) => i.words.length && !i.unread && !i.as)
          .map((i) => tallOf(i.words.map((w) => w.t).join(" "))),
      ) || 0.78);
  }
  /* type whose letters are as high as the ink above them; m: how large the ink is shown */
  size(l, m, least = 15) {
    return clamp((l.mh * 0.9 * m) / this.tall(l), least, 30);
  }
  scale(l, px) {
    return (px * this.tall(l)) / (l.mh * 0.9);
  }
  widthOf(w, px) {
    return w.it.sign || w.as ? 74 : w.unread ? 58 : wideOf(w.t, px, w.it.bold);
  }
  word(w, x, y, px, h) {
    const st = this.page.state(w),
      said = w.it.sign ? "signature" : w.as ? AS[w.as] : st === "unread" ? "not read" : "",
      d = el("span", "w", said || w.t);
    d.dataset.state = st;
    if (said) d.dataset.said = "";
    d.dataset.key = w.key;
    if (SOFT.has(w.it.kind)) d.dataset.soft = "";
    if (w.it.bold) d.dataset.bold = "";
    d.style.cssText = `left:${x}px;top:${y}px;line-height:${h}px${said ? "" : `;font-size:${px}px`}`;
    return d;
  }
  tick(it, x, y, z) {
    const d = el("span", "t-tick");
    d.dataset.on = String(it.on);
    d.style.cssText = `left:${x}px;top:${y}px;width:${z}px;height:${z}px`;
    return d;
  }
  ink(x, y, sx, sy, sw, sh, m) {
    const d = el("div", "ink", this.pic.piece(sx, sy, sw, sh, this.page.p.width));
    d.style.cssText = `left:${x}px;top:${y}px;width:${sw * m}px;height:${sh * m}px`;
    return d;
  }
  atoms(items, px) {
    return items.flatMap((it) =>
      it.tick
        ? [{ it, a: it.box[0], b: it.box[2], w: px * 0.85 }]
        : [...it.words].sort((a, b) => a.a - b.a).map((q) => ({ q, it, a: q.a, b: q.b, w: this.widthOf(q, px) })),
    );
  }
  put(box, a, y, px, h) {
    box.append(a.q ? this.word(a.q, a.x, y, px, h) : this.tick(a.it, a.x, y + (h - px * 0.8) / 2, px * 0.8));
  }

  /* the paper is near enough to read: only the type, straight under the ink */
  layDirect(l, px = this.size(l, this.s)) {
    const box = el("div", "lay"),
      s = this.s,
      lo = clamp(this.page.x0 * s + this.tx, -1e4, 6),
      hi = Math.max(this.W - 6, this.page.x1 * s + this.tx),
      all = this.atoms(l.items, px),
      gap = px * 0.28,
      h = Math.round(px * 1.5);
    all.forEach((a) => (a.want = a.a * s + this.tx));
    const rows = [];
    let r = null;
    for (const a of all) {
      if (!r || r.w + gap + a.w > hi - lo) rows.push((r = { w: a.w, L: [a] }));
      else {
        r.w += gap + a.w;
        r.L.push(a);
      }
    }
    rows.forEach((r, k) => {
      settle(r.L, lo, hi, gap);
      r.L.forEach((a) => this.put(box, a, 6 + k * h, px, h));
    });
    return { box, h: rows.length * h + 13 };
  }
  /* the paper is too small to judge: the line comes closer, each piece of ink with its type under it. As large as one row allows;
     two rows only when the type would be too small */
  layClose(l) {
    for (let px = this.phone ? 20 : 22; px >= 15; px--) {
      const r = this.rows(l, px);
      if (r.n === 1) return r;
    }
    return this.rows(l, 16);
  }
  rows(l, px0) {
    const box = el("div", "lay"),
      W = this.W - 12,
      m0 = Math.max(this.scale(l, px0), this.s),
      px = this.size(l, m0),
      chunks = [];
    let c = null;
    for (const a of this.atoms(l.items, px)) {
      const gap = c ? (a.a - c.b) * m0 : 0,
        ink = c ? (Math.max(c.b, a.b) - c.a) * m0 + 8 : 0,
        cell = c && a.it.cell !== c.cell;
      if (!c || cell || gap > 34 || ink > W || (!cell && a.it.cell === undefined && c.need + a.w + 5 > W))
        chunks.push((c = { a: a.a, b: a.b, need: a.w, atoms: [a], cell: a.it.cell }));
      else {
        c.b = Math.max(c.b, a.b);
        c.need += a.w + 5;
        c.atoms.push(a);
      }
    }
    const rows = [];
    let r = null;
    for (const k of chunks) {
      this.cut(k, l, m0, W);
      k.w = Math.min(W, Math.max(k.ink, k.need + 4));
      if (!r || r.w + 6 + k.w > W) rows.push((r = { w: k.w, k: [k] }));
      else {
        r.w += 6 + k.w;
        r.k.push(k);
      }
    }
    let y = 7;
    for (const row of rows) {
      row.k.forEach((k) => (k.want = ((k.a + k.b) / 2) * this.s + this.tx - k.w / 2));
      settle(row.k, 6, 6 + W, 6);
      y = this.row(box, row.k, y, px, Math.max(...row.k.map((k) => k.h * k.m)));
    }
    return { box, h: y + 2, n: rows.length };
  }
  /* the piece of paper a chunk is cut from: by the reach of its own writing, and a little more, so that no letter loses its head */
  cut(k, l, m0, W, pad = 4) {
    const v = k.atoms.map((a) => a.it.box),
      t = Math.min(...v.map((b) => b[1])),
      e = Math.max(...v.map((b) => b[3])),
      more = Math.max(e - t, l.mh * 0.8) * 0.14;
    k.y = Math.max(0, t - more);
    k.h = e + more - k.y;
    k.m = Math.min(m0, (W - 2 * pad) / (k.b - k.a + 1), 96 / k.h);
    k.sx = k.a - pad / k.m;
    k.sw = k.b - k.a + (2 * pad) / k.m;
    k.ink = k.sw * k.m;
  }
  /* one row of pieces with their type; gives the y where the next begins */
  row(box, L, y, px, h) {
    const th = Math.round(px * 1.5);
    for (const k of L) {
      const ix = k.x + (k.right ? k.w - k.ink : k.left ? 0 : (k.w - k.ink) / 2);
      box.append(this.ink(ix, y + (h - k.h * k.m) / 2, k.sx, k.y, k.sw, k.h, k.m));
      k.atoms.forEach((a) => (a.want = ix + (a.a - k.sx) * k.m));
      settle(k.atoms, k.x, k.x + k.w, 5);
      k.atoms.forEach((a) => this.put(box, a, y + h + 1, px, th));
    }
    return y + h + th + 6;
  }

  /* ---- a table keeps still: one scale and one set of columns for all its rows, worked out once */
  table(b) {
    let T = this.sets.get(b);
    if (T && T.s === this.s && T.W === this.W && (T.direct || T.tx === Math.round(this.tx / 3))) return T;
    const L = this.page.lines.filter((l) => l.table === b),
      W = this.W - 12,
      mh = median(L.map((l) => l.mh)),
      ref = { mh, items: L.flatMap((l) => l.items), tall: undefined },
      cols = [...new Set(ref.items.filter((i) => i.cols === 1).map((i) => i.col))].sort((p, q) => p - q);
    T = {
      s: this.s,
      W: this.W,
      tx: Math.round(this.tx / 3),
      mh,
      ref,
      cols,
      loose: new Set(),
      direct: mh * this.s >= 13,
    };
    this.sets.set(b, T);
    if (T.direct) {
      // near: the widest row decides the size of all
      let px = this.size(ref, this.s, 14);
      const room = Math.max(this.W - 12, (this.page.x1 - this.page.x0) * this.s),
        need = (l, p) => this.atoms(l.items, p).reduce((s, a) => s + a.w + p * 0.28, 0);
      while (px > 14 && L.some((l) => need(l, px) > room)) px -= 0.5;
      T.px = Math.max(14, px);
      return T;
    }
    const cells = (l) => {
        const M = new Map();
        for (const it of l.items) {
          const c = M.get(it.col) ?? { col: it.col, items: [], span: it.cols > 1 };
          c.items.push(it);
          c.a = Math.min(c.a ?? 1e9, it.box[0]);
          c.b = Math.max(c.b ?? 0, it.box[2]);
          M.set(it.col, c);
        }
        return M;
      },
      R = L.map((l) => ({ l, M: cells(l), head: l.items.every((i) => i.kind === "head") }));
    if (R.every((r) => r.head)) R.forEach((r) => (r.head = false));
    const need = (c, px, m) =>
      Math.max((c.b - c.a) * m + 4, this.atoms(c.items, px).reduce((s, a) => s + a.w + 5, -5) + 2);
    const widths = (px, k = 1) => {
        const m = Math.max(this.scale(ref, px) * k, this.s);
        return {
          m,
          w: cols.map((col) =>
            Math.max(
              18,
              ...R.filter((r) => !r.head && !T.loose.has(r.l.i)).map((r) => {
                const c = r.M.get(col);
                return c && !c.span ? need(c, px, m) : 0;
              }),
            ),
          ),
        };
      },
      sum = (w) => w.reduce((s, v) => s + v + 6, -6);
    let px = this.phone ? 19 : 22,
      g = widths(px);
    while (sum(g.w) > W && px > 14) g = widths((px = Math.max(14, px - 0.5)));
    let k = 1;
    while (sum(g.w) > W && g.m > this.s) g = widths(px, (k -= 0.04)); // the type stays readable; the ink comes a little less near
    /* still too wide: the rows that ask for most wrap, the others keep their columns */
    for (let t = 0; sum(g.w) > W && t < L.length; t++) {
      let worst = null;
      cols.forEach((col, n) =>
        R.forEach((r) => {
          const c = r.M.get(col);
          if (!c || c.span || r.head || T.loose.has(r.l.i) || need(c, px, g.m) < g.w[n]) return;
          const second = Math.max(
              18,
              ...R.filter((o) => o !== r && !o.head && !T.loose.has(o.l.i)).map((o) => {
                const d = o.M.get(col);
                return d && !d.span ? need(d, px, g.m) : 0;
              }),
            ),
            win = g.w[n] - second;
          if (!worst || win > worst.win) worst = { win, i: r.l.i };
        }),
      );
      if (!worst) break;
      T.loose.add(worst.i);
      g = widths(px, k);
    }
    R.forEach((r) => {
      if (
        r.head &&
        cols.some((col, n) => {
          const c = r.M.get(col);
          return c && !c.span && need(c, px, g.m) > g.w[n] + 4;
        })
      )
        T.loose.add(r.l.i);
    }); // heads are longer than what stands under them: they wrap by themselves
    T.px = px;
    T.m = g.m;
    const box = cols.map((col) => {
      const c = R.map((r) => r.M.get(col)).filter((c) => c && !c.span),
        span = (k) => Math.max(...c.map((x) => x[k])) - Math.min(...c.map((x) => x[k]));
      return {
        a: median(c.map((x) => x.a)),
        b: median(c.map((x) => x.b)),
        right: c.length > 2 && span("b") < span("a") * 0.8,
      };
    });
    T.place = cols.map((col, n) => ({
      col,
      w: g.w[n],
      right: box[n].right,
      want: ((box[n].a + box[n].b) / 2) * this.s + this.tx - g.w[n] / 2,
    }));
    settle(T.place, 6, 6 + W, 6);
    const high = R.flatMap((r) =>
      [...r.M.values()].map(
        (c) => Math.max(...c.items.map((i) => i.box[3])) - Math.min(...c.items.map((i) => i.box[1])),
      ),
    ).filter((h) => h < mh * 1.9);
    T.slot = (Math.max(mh, ...high) + mh * 0.28) * T.m;
    return T;
  }
  layRow(l, T) {
    if (T.direct) return this.layDirect(l, T.px);
    const box = el("div", "lay");
    if (T.loose.has(l.i) || l.items.some((i) => i.cols > 1)) return this.rows(l, T.px);
    const L = [];
    for (const p of T.place) {
      const items = l.items.filter((i) => i.col === p.col);
      if (!items.length) continue;
      const atoms = this.atoms(items, T.px),
        k = {
          a: atoms[0].a,
          b: Math.max(...atoms.map((a) => a.b)),
          atoms,
          x: p.x,
          w: p.w,
          right: p.right,
          left: !p.right,
        };
      this.cut(k, l, T.m, p.w, 2);
      L.push(k);
    }
    const y = this.row(box, L, 7, T.px, Math.max(T.slot, ...L.map((k) => k.h * k.m)));
    return { box, h: y + 2 };
  }

  /* one word under the glass: its ink as large as the screen allows, its letters set under it, each to be touched */
  layWord(l, w) {
    const box = el("div", "lay lay-word"),
      it = w.it,
      { a, b } = w,
      W = this.W,
      hh = clamp(it.box[3] - it.box[1], l.mh * 0.8, l.mh * 2.4),
      m = Math.max(this.s, Math.min((this.phone ? 42 : 48) / (hh * 0.9), (W - 60) / (b - a), 6));
    const y0 = (it.box[1] + it.box[3]) / 2 - hh * 0.74,
      h = hh * 1.48 * m,
      half = ((b - a) * m) / 2 + 14,
      cx = clamp(
        clamp(((a + b) / 2) * this.s + this.tx, W * 0.5 - 60, W * 0.5 + 60),
        Math.min(half, W / 2),
        Math.max(W - half, W / 2),
      ),
      off = cx - ((a + b) / 2) * m;
    box.append(this.ink(0, 0, -off / m, y0, W / m, hh * 1.48, m));
    const ring = el("i", "ring");
    ring.style.cssText = `left:${a * m + off - 10}px;top:${h / 2 - hh * m * 0.5 - 6}px;width:${(b - a) * m + 20}px;height:${hh * m + 12}px`;
    box.append(ring);
    const t = el("div", "letters"),
      txt = this.draft ?? w.t,
      ch = [...txt],
      z = clamp((W - 24) / Math.max(1, ch.length) / 0.95, 17, this.phone ? 34 : 38);
    ch.forEach((c, n) => {
      const q = el("button", "letter", c),
        can = family(c);
      q.type = "button";
      q.dataset.n = n;
      if (can) q.setAttribute("aria-pressed", n === this.letter);
      else {
        q.dataset.plain = "";
        q.disabled = true;
      }
      t.append(q);
    });
    if (!ch.length)
      t.append(
        el(
          "span",
          "none",
          this.draft !== undefined
            ? " "
            : w.as
              ? { signature: "A signature", nothing: "Not writing" }[w.as]
              : it.sign
                ? "A signature"
                : "Nothing was read here",
        ),
      );
    const tw = (ch.length * z * 0.95) / 2,
      mid = clamp(((a + b) / 2) * m + off, Math.min(W / 2, tw + 8), Math.max(W / 2, W - tw - 8));
    t.style.cssText = `top:${h + 4}px;font-size:${z}px;transform:translateX(${mid - W / 2}px)`;
    if (this.drawn === w.key && this.page.state(w) === "ok") {
      t.classList.add("letters-kept");
      t.style.setProperty("--l", W / 2 - tw + "px");
      t.style.setProperty("--w", tw * 2 + "px");
    }
    box.append(t);
    return { box, h: h + Math.max(48, z * 1.5) + 14 };
  }

  /* ---- drawing */
  at(i, H, all = this.H) {
    // where the gap opens on the screen: it goes slowly down as the paper goes up
    const L = this.page.lines,
      s = this.s,
      b0 = L[0].bot,
      span = Math.max(1, L.at(-1).bot - b0),
      first = Math.min(b0 * s, all * 0.22) + (this.phone ? 6 : 14),
      room = Math.max(60, all * (this.focus ? 0.42 : 0.6));
    return this.within(first + ((Math.min(room, first + span * s * 0.62) - first) * (L[i].bot - b0)) / span, H, all);
  }
  within(y, H, all = this.H) {
    return Math.max(Math.min(y, all - H - Math.min(46, all * 0.12)), Math.min(44, all * 0.2));
  }
  /* opens line i so that its gap begins at y: the side that was touched stays where it is. On the way there the opening goes over to
     that place; with the next lines it goes back to its own */
  pin(i, y) {
    const was = this.bent(this.u);
    this.bias = { i, y: y - this.at(i, this.lay(i).h), from: this.u, was, on: i !== this.u };
  }
  bent(u) {
    const b = this.bias;
    if (!b) return 0;
    if (b.on) return mix(b.was, b.y, clamp(Math.abs(u - b.from) / Math.abs(b.i - b.from), 0, 1));
    return b.y * Math.max(0, 1 - Math.abs(u - b.i) / 5);
  }
  draw() {
    if (!this.raf && !this.gone)
      this.raf = requestAnimationFrame(() => {
        this.raf = 0;
        if (this.root.isConnected && this.W && this.H) this.paint();
      });
  }
  paint() {
    if (this.gone || !this.H) return;
    const L = this.page.lines,
      n = L.length;
    if (!n) return this.bare();
    if (!this.fitS) this.fit();
    const u = clamp(this.u, 0, n - 1),
      i = Math.min(Math.floor(u), n - 1),
      p = u - i,
      j = Math.min(i + 1, n - 1),
      s = this.s,
      A = this.lay(i),
      B = p ? this.lay(j) : A;
    const h = Math.max(0, mix(A.h, B.h, p) + this.extra) * this.open,
      Y = this.within(mix(this.at(i, A.h), this.at(j, B.h), p) + (this.focus ? 0 : this.bent(u)), mix(A.h, B.h, p)),
      o = this.open,
      up = Y - mix(L[i].bot, L[j].bot, p) * s,
      cutLow = p ? L[j].next : L[i].next,
      down = mix(up, Y + h - mix(L[i].next, L[j].next, p) * s, o);
    const [top, strip, low] = this.leaves,
      set = (l, y, hh, org) => {
        l.hidden = hh <= 0;
        if (hh <= 0) return;
        l.style.transform = `translateY(${y}px)`;
        l.style.height = hh + "px";
        l.c.style.transform = `translate(${this.tx}px,${org - y}px) scale(${s})`;
      };
    const st = L[i].next,
      sb = L[j].bot,
      sOrg = mix(Y + h - st * s, Y - sb * s, p),
      lowY = down + cutLow * s;
    this.top = { up, down, Y, h };
    set(top, 0, Math.max(0, up + L[i].bot * s), up);
    if (p) set(strip, sOrg + st * s, (sb - st) * s, sOrg);
    else strip.hidden = true;
    set(low, lowY, this.H - lowY, down);
    this.slip.style.transform = `translateY(${Y}px)`;
    this.slip.style.height = h + "px";
    if (this.sa.now !== A.box) {
      this.sa.replaceChildren(A.box);
      this.sa.now = A.box;
      if (this.sb.now === A.box) this.sb.now = null;
    }
    if (p && this.sb.now !== B.box) {
      this.sb.replaceChildren(B.box);
      this.sb.now = B.box;
    }
    const a = p ? clamp(sOrg + st * s - Y, 0, h) : h,
      b = p ? clamp(sOrg + sb * s - Y, 0, h) : h;
    this.sa.style.clipPath = `inset(0 0 ${Math.max(0, h - a)}px 0)`;
    this.sb.hidden = !p;
    this.sb.style.clipPath = `inset(${b}px 0 0 0)`;
    const x0 = Math.max(0, this.tx),
      x1 = Math.min(this.W, this.tx + this.page.p.width * s);
    for (const [e, y] of [
      [this.lipA, Y],
      [this.lipB, Y + h],
    ]) {
      e.style.transform = `translate(${x0}px,${y}px)`;
      e.style.width = x1 - x0 + "px";
      e.style.opacity = o * Math.min(1, h / 20);
    }
    this.mark(L[this.line], p > 0.5 ? sOrg : up, clamp(1 - Math.min(p, 1 - p) * 4, 0, 1) * o);
    if (this.line !== this.told) {
      this.told = this.line;
      this.on.line?.(this.line);
    }
    this.on.paint?.(this);
  }
  /* a page with no line on it: only the paper */
  bare() {
    const { p } = this.page,
      W = this.W,
      H = this.H;
    if (!W || !H) return;
    this.fitS = this.s = Math.min((W - 24) / p.width, (H - 24) / p.height);
    this.tx = (W - p.width * this.s) / 2;
    this.top = null;
    const [t, a, b] = this.leaves;
    for (const x of [a, b, this.lipA, this.lipB, this.slip, this.marks]) x.hidden = true;
    t.hidden = false;
    t.style.height = H + "px";
    t.c.style.transform = `translate(${this.tx}px,${(H - p.height * this.s) / 2}px) scale(${this.s})`;
  }
  mark(l, org, op) {
    // a stroke under each word of the line, on the paper itself
    const key = [l.i, this.s.toFixed(3), this.rev, this.focus?.key].join("|");
    if (this.marks.key !== key) {
      this.marks.key = key;
      const s = this.s;
      this.marks.replaceChildren(
        ...l.words.map((w) => {
          const e = el("i", "under"),
            st = this.page.state(w);
          e.dataset.state = st || "read";
          e.style.cssText = `left:${w.a * s}px;top:${Math.min(w.it.box[3], l.b) * s + 1}px;width:${Math.max(3, (w.b - w.a) * s)}px`;
          if (this.drawn === w.key) e.classList.add("under-new");
          return e;
        }),
      );
    }
    this.marks.style.transform = `translate(${this.tx}px,${org}px)`;
    this.marks.style.opacity = op;
  }

  /* ---- movement */
  to(u, ms, then) {
    cancelAnimationFrame(this.fly);
    const a = this.u,
      b = (this.aim = clamp(u, 0, Math.max(0, this.page.lines.length - 1))),
      t0 = performance.now();
    ms = calm() ? 0 : (ms ?? clamp(150 + Math.abs(b - a) * 45, 170, 620));
    const go = (t) => {
      if (this.gone) return;
      const p = ms ? clamp((t - t0) / ms, 0, 1) : 1;
      this.u = p === 1 ? b : a + (b - a) * (1 - (1 - p) ** 3);
      this.paint();
      if (p < 1) this.fly = requestAnimationFrame(go);
      else {
        this.settled();
        then?.();
      }
    };
    this.fly = requestAnimationFrame(go);
  }
  settled() {
    this.aim = undefined;
    if (this.bias?.on) this.bias = { i: this.line, y: this.bent(this.u) };
    const l = this.page.lines[this.line];
    if (!l) return;
    const a = l.x0 * this.s + this.tx,
      b = l.x1 * this.s + this.tx;
    if (b < 40 || a > this.W - 40) {
      this.tx += a > this.W - 40 ? this.W * 0.2 - a : this.W * 0.8 - b;
      this.hold();
      this.draw();
    }
    this.on.rest?.(this.line);
  }
  part(v = 1, ms = 380) {
    const a = this.open,
      t0 = performance.now();
    if (calm()) ms = 0;
    const go = (t) => {
      if (this.gone) return;
      const p = ms ? clamp((t - t0) / ms, 0, 1) : 1;
      this.open = mix(a, v, 1 - (1 - p) ** 3);
      this.paint();
      if (p < 1) requestAnimationFrame(go);
    };
    requestAnimationFrame(go);
  }
  swap(change) {
    // the gap changes its height without a jump
    if (!this.page.lines.length) return change();
    const before = this.top?.h ?? 0;
    cancelAnimationFrame(this.grow);
    change();
    this.marks.key = "";
    this.extra = 0;
    if (!this.W || !this.H) return;
    const d = before - this.lay(this.line).h,
      t0 = performance.now();
    if (calm() || Math.abs(d) < 1 || this.open < 1) return this.draw();
    this.extra = d;
    const go = (t) => {
      const p = clamp((t - t0) / 220, 0, 1);
      this.extra = d * (1 - p) ** 3;
      this.paint();
      if (p < 1 && !this.gone) this.grow = requestAnimationFrame(go);
      else this.extra = 0;
    };
    this.grow = requestAnimationFrame(go);
  }
  look(w) {
    this.swap(() => {
      this.focus = w;
      this.letter = -1;
      this.draft = undefined;
    });
    if (w && (w.it.line !== this.u || this.aim !== undefined)) this.to(w.it.line);
  } // one word under the glass, or none
  step(i) {
    const L = this.page.lines,
      d = L[Math.min(i + 1, L.length - 1)].bot - L[i].bot;
    return clamp(d * this.s, 34, 74);
  }

  /* fingers, mouse and wheel; the clean copy beside the paper uses the same ones */
  hands(r, tap, before) {
    const T = new Map(),
      stop = new AbortController(),
      sig = { signal: stop.signal };
    let start, axis, v, last, aim, rest;
    r.addEventListener(
      "pointerdown",
      (e) => {
        if (e.button || e.target.closest("button")) return;
        before?.();
        T.set(e.pointerId, e);
        if (!this.page.lines.length) return;
        if (T.size === 1) aim = this.aim ?? Math.round(this.u);
        cancelAnimationFrame(this.fly);
        try {
          r.setPointerCapture(e.pointerId);
        } catch {}
        if (T.size === 1) {
          start = { x: e.clientX, y: e.clientY, tx: this.tx, target: e.target };
          axis = "";
          v = 0;
          last = e;
        } else {
          axis = "pinch";
          const [a, b] = [...T.values()];
          start = { d: Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY) };
        }
      },
      sig,
    );
    r.addEventListener(
      "pointermove",
      (e) => {
        if (!T.has(e.pointerId) || !start) return;
        const was = T.get(e.pointerId);
        T.set(e.pointerId, e);
        if (axis === "pinch") {
          if (T.size !== 2) return;
          const [a, b] = [...T.values()],
            d = Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY),
            box = r.getBoundingClientRect(),
            c = (a.clientX + b.clientX) / 2 - box.left + (this.W - box.width) / 2;
          this.tx += (e.clientX - was.clientX) / 2;
          this.zoom(d / Math.max(1, start.d), c);
          start.d = d;
          return;
        }
        const dx = e.clientX - start.x,
          dy = e.clientY - start.y;
        if (!axis && Math.hypot(dx, dy) > 6)
          axis = Math.abs(dx) > Math.abs(dy) * 1.2 && this.s > this.fitS * 1.02 ? "x" : "y";
        if (axis === "x") {
          this.tx = start.tx + dx;
          this.hold();
          this.draw();
        }
        if (axis === "y" && !this.focus) {
          const dt = Math.max(1, e.timeStamp - last.timeStamp),
            du = -(e.clientY - was.clientY) / this.step(this.line);
          v = mix(v, du / dt, 0.4);
          last = e;
          const b = this.line;
          this.u = clamp(this.u + du, 0, this.page.lines.length - 1);
          if (this.line !== b && e.pointerType === "touch") buzz();
          this.draw();
        }
      },
      sig,
    );
    const end = (e) => {
      if (!T.delete(e.pointerId) || !start) return;
      const back = () => {
        if (this.u % 1 || this.u !== aim) this.to(aim);
        else this.aim = undefined;
      }; // a touch may have stopped the paper between two lines
      if (axis === "pinch") {
        if (!T.size) {
          axis = "";
          back();
        }
        return;
      }
      if (axis === "y" && !this.focus)
        return this.to(Math.round(this.u + clamp((e.timeStamp - last.timeStamp > 90 ? 0 : v) * 170, -14, 14)));
      const moving = this.u % 1 || this.u !== aim;
      if (!axis && e.type === "pointerup" && !moving) tap(e, start.target);
      else back();
    };
    r.addEventListener("pointerup", end, sig);
    r.addEventListener("pointercancel", end, sig);
    r.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        if (!this.page.lines.length) return;
        before?.();
        if (e.ctrlKey) {
          const b = r.getBoundingClientRect();
          return this.zoom(Math.exp(-e.deltaY / 220), e.clientX - b.left + (this.W - b.width) / 2);
        }
        if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
          this.tx -= e.deltaX;
          this.hold();
          return this.draw();
        }
        if (this.focus) return;
        if (Math.abs(e.deltaY) >= 90) return this.to(Math.round(this.aim ?? this.u) + Math.sign(e.deltaY), 170);
        cancelAnimationFrame(this.fly);
        this.u = clamp(this.u + e.deltaY / 60, 0, this.page.lines.length - 1);
        this.draw();
        clearTimeout(rest);
        rest = setTimeout(() => this.gone || this.to(Math.round(this.u)), 130);
      },
      { ...sig, passive: false },
    );
    return () => stop.abort();
  }
  tap(e, target) {
    const key = target.closest?.(".w")?.dataset.key;
    if (key) return this.on.word?.(this.page.find(key));
    const b = this.root.getBoundingClientRect(),
      x = e.clientX - b.left,
      y = e.clientY - b.top,
      t = this.top,
      now = performance.now();
    if (!t) return;
    if (this.tapped && now - this.tapped.t < 320 && Math.hypot(x - this.tapped.x, y - this.tapped.y) < 30) {
      this.tapped = null;
      clearTimeout(this.soon);
      return this.near(this.s > this.fitS * 1.3 ? this.fitS : Math.max(this.fitS * 2, 15 / this.page.mh), x);
    }
    this.tapped = { t: now, x, y };
    if (y >= t.Y && y <= t.Y + t.h) return;
    const org = y < t.Y ? t.up : t.down,
      py = (y - org) / this.s,
      L = this.page.lines;
    let k = 0;
    L.forEach((l, i) => {
      if (Math.abs(l.c - py) < Math.abs(L[k].c - py)) k = i;
    });
    if (py < L[k].a - this.page.mh * 2 || py > L[k].b + this.page.mh * 2) return; // empty paper
    if (k !== this.line) {
      if (this.focus) return this.on.leave?.(k);
      this.pin(k, org + L[k].bot * this.s);
      return this.to(k);
    }
    const px = (x - this.tx) / this.s,
      hit = L[k].words.find((w) => px >= w.a - 4 && px <= w.b + 4);
    if (hit) this.soon = setTimeout(() => !this.gone && this.on.word?.(hit), 200);
  }
}
