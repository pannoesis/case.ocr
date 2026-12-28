/* The page set again in clean type at the very same places, moving with the paper as one sheet: one position, one zoom.
   Where the paper opens, this copy opens too, and its line lies in the middle of the same pink band. */
import { el, clamp, mix, median } from "./ui.js";
import { wideOf, tallOf, isFidel } from "./model.js";

/* few sizes, as a printer would have them: near ones become one. A run keeps one size and one width of letter */
function sizes(pg) {
  const R = pg.items.filter((i) => i.words.length && !i.unread && !i.as);
  R.forEach((i) => (i.fs = ((i.box[3] - i.box[1]) * 0.9) / tallOf(i.words.map((w) => w.t).join(" "))));
  let g = [];
  const close = () => {
    const m = median(g.map((i) => i.fs));
    g.forEach((i) => (i.fs = m));
    g = [];
  };
  [...R]
    .sort((a, b) => a.fs - b.fs)
    .forEach((i) => {
      if (g.length && i.fs > g[0].fs * 1.34) close();
      g.push(i);
    });
  if (g.length) close();
  pg.p.blocks.forEach((b, bi) => {
    if (b.type !== "table") return;
    for (const k of ["head", "cell"]) {
      const L = R.filter((i) => i.b === bi && i.kind === k);
      if (L.length) {
        const m = Math.min(
          median(L.map((i) => i.fs)),
          b.box && b.n_rows ? ((b.box[3] - b.box[1]) / b.n_rows) * 0.78 : 1e3,
        );
        L.forEach((i) => (i.fs = m));
      }
    }
  }); // a table is set in one size
  /* never larger than the way to the line above or below it allows, so that no two lines lie in each other */
  const mid = (i) => (i.box[1] + i.box[3]) / 2;
  for (const i of R) {
    let near = 1e9;
    for (const o of R)
      if (o !== i && o.line !== i.line && Math.min(i.box[2], o.box[2]) - Math.max(i.box[0], o.box[0]) > 4)
        near = Math.min(near, Math.abs(mid(o) - mid(i)));
    i.most = Math.max(near / 1.04, i.fs * 0.6);
  }
  R.forEach((i) => (i.fs = Math.min(i.fs, i.most)));
  for (const l of pg.lines) {
    const W = l.items
      .filter((i) => !i.tick)
      .flatMap((i) => i.words)
      .sort((a, b) => a.a - b.a);
    W.forEach((w, k) => (w.stop = W[k + 1]?.a ?? pg.p.width));
  }
  for (const it of R) {
    const L = it.words,
      n = L.length,
      own = L.map((w) => wideOf(w.t, 1, it.bold)),
      ink = L.map((w) => w.b - w.a),
      sum = (a) => a.reduce((s, v) => s + v, 0),
      long = (w) => [...w.t].length,
      all = L.map((w) => w.t).join(" ");
    let fs = it.fs;
    const r = ((it.box[2] - it.box[0]) * 1.02) / (sum(own) * fs + (n - 1) * fs * 0.28);
    let sx = clamp(r, 1, 1.12);
    if (r < 1) {
      sx = Math.max(0.86, r);
      fs *= Math.min(1, r / sx);
    } // narrower a little, then smaller
    const cells = n < 3 && it.cell === undefined && /^[\d(). -]{6,}$/.test(all) && !/^\d+\.\d\d$/.test(all),
      most = cells ? 1.4 : isFidel(all) ? 0 : 0.09,
      loose = clamp((sum(ink) - sum(own) * fs * sx) / Math.max(1, sum(L.map(long)) - n), 0, fs * most);
    L.forEach((w, i) => {
      const room = Math.max(4, w.stop - w.a - fs * 0.25),
        o = own[i] * fs * sx,
        ls = clamp((Math.max(ink[i], o) - o) / Math.max(1, long(w) - 1), 0, loose),
        whole = own[i] * fs + ls * (long(w) - 1),
        k = Math.min(1, room / (whole * sx));
      w.set = {
        fs: k < 0.86 ? fs * Math.max(k / 0.86, 0.5) : fs,
        sx: k < 1 ? Math.min(sx, 1) * Math.max(k, 0.86) : sx,
        ls,
      };
    });
    it.set = fs;
  }
}
function rules(b, put) {
  const [x0, y0, x1, y1] = b.box,
    cols = [x0],
    rows = [y0],
    of = (k, i) =>
      b.cells
        .filter((c) => c[k] === i && c.runs.length && (k === "col" ? c.cols : c.rows) <= 1)
        .flatMap((c) => c.runs.map((r) => r.box));
  for (let i = 1; i < b.n_cols; i++) {
    const l = of("col", i - 1),
      r = of("col", i),
      a = l.length ? Math.max(...l.map((q) => q[2])) : cols.at(-1),
      z = r.length ? Math.min(...r.map((q) => q[0])) : a + 20;
    cols.push(Math.max(cols.at(-1), (a + z) / 2));
  }
  for (let i = 1; i < b.n_rows; i++) {
    const l = of("row", i - 1),
      r = of("row", i),
      a = l.length ? Math.max(...l.map((q) => q[3])) : rows.at(-1),
      z = r.length ? Math.min(...r.map((q) => q[1])) : a + 20;
    rows.push(Math.max(rows.at(-1), (a + z) / 2));
  }
  cols.push(x1);
  rows.push(y1);
  const joined = (r, c) => b.cells.find((x) => r >= x.row && r < x.row + x.rows && c >= x.col && c < x.col + x.cols);
  /* a rule stops at a joined cell */
  for (let r = 0; r <= b.n_rows; r++)
    for (let c = 0; c < b.n_cols; c++) {
      const a = r && joined(r - 1, c);
      if (r && r < b.n_rows && a && a === joined(r, c)) continue;
      put("t-row", cols[c], rows[r], cols[c + 1] - cols[c], 0);
    }
  for (let c = 0; c <= b.n_cols; c++)
    for (let r = 0; r < b.n_rows; r++) {
      const a = c && joined(r, c - 1);
      if (c && c < b.n_cols && a && a === joined(r, c)) continue;
      put("t-col", cols[c], rows[r], 0, rows[r + 1] - rows[r]);
    }
}
export function typeSheet(pg, pic, trace) {
  const { p } = pg,
    sheet = el("div", "type");
  sizes(pg);
  sheet.style.cssText = `width:${p.width}px;height:${p.height}px`;
  const put = (cls, x, y, w, h) => {
    const d = el("i", cls);
    d.style.cssText = `left:${x}px;top:${y}px;width:${w}px;height:${h}px`;
    sheet.append(d);
    return d;
  };
  if (trace) put("t-trace", 0, 0, p.width, p.height).style.backgroundImage = `url("${trace}")`;
  p.blocks.forEach((b) => {
    if (b.type === "picture" && b.box) put("t-pic", b.box[0], b.box[1], b.box[2] - b.box[0], b.box[3] - b.box[1]);
    if (b.type === "table" && b.box && b.n_rows) rules(b, put);
  });
  for (const it of pg.items) {
    const [x0, y0, x1, y1] = it.box,
      w = x1 - x0,
      h = y1 - y0;
    if (it.tick) {
      put("t-tick", x0, y0, w, h).dataset.on = String(it.on);
      continue;
    }
    if (it.as === "nothing") continue;
    if (it.unread || it.as) {
      const d = put("t-unread", x0, y0, w, h),
        c = pic.img && pic.piece(x0, y0, w, h, p.width);
      d.dataset.key = it.words[0].key;
      if (it.as || it.sign) d.dataset.state = "sign";
      if (c) {
        d.style.backgroundImage = `url("${c.toDataURL("image/jpeg", 0.8)}")`;
      }
      continue;
    }
    for (const q of it.words) {
      const { fs, sx, ls } = q.set,
        d = el("span", "t-w", q.t);
      d.dataset.kind = it.kind;
      d.dataset.state = pg.state(q);
      d.dataset.key = q.key;
      d.style.cssText = `left:${q.a}px;top:${(y0 + y1) / 2 - fs * 0.72 + (it.set - fs) * 0.3}px;font-size:${fs}px;line-height:${fs * 1.44}px${Math.abs(sx - 1) > 0.001 ? `;transform:scaleX(${sx})` : ""}${ls > 0.2 ? `;letter-spacing:${ls}px` : ""}${it.bold ? ";font-weight:700" : ""}`;
      sheet.append(d);
    }
  }
  return sheet;
}

export class Twin {
  constructor(side, desk) {
    Object.assign(this, { side, desk });
    this.root = el("div", "twin");
    this.band = el("div", "band");
    this.leaves = ["top", "one", "two", "low"].map((k) => {
      const l = el("div", "leaf twin-" + k),
        c = el("div", "sheet sheet-type");
      l.append(c);
      l.c = c;
      return l;
    });
    this.root.append(this.band, ...this.leaves);
    side.replaceChildren(this.root);
    this.fill();
    const st = desk.stage;
    this.off = st.hands(
      this.root,
      (e, t) => this.tap(e, t),
      () => desk.touched?.(),
    );
    desk.trace?.()?.then((u) => {
      if (u && !this.gone) {
        this.url = u;
        this.fill(true);
      }
    });
  }
  end() {
    this.gone = true;
    this.off();
  }
  fill(fresh) {
    const { page, pic } = this.desk,
      s = typeSheet(page, pic, this.url);
    if (fresh) s.classList.add("type-fresh");
    this.leaves.forEach((l, k) => {
      l.c.style.cssText += `;width:${page.p.width}px;height:${page.p.height}px`;
      l.c.replaceChildren(k ? s.cloneNode(true) : s);
    });
    this.desk.stage.draw();
  }
  geometry(st) {
    // the same opening as on the paper; on a phone the copy lies under it and opens at its own height
    const L = st.page.lines,
      u = clamp(st.u, 0, L.length - 1),
      i = Math.floor(u),
      j = Math.min(i + 1, L.length - 1),
      p = u - i,
      s = st.s,
      W = this.root.clientWidth,
      H = this.root.clientHeight;
    if (this.desk.beside()) {
      const d = this.root.getBoundingClientRect().top - st.root.getBoundingClientRect().top;
      return { i, j, p, s, W, H, L, Y: st.top.Y - d, h: st.top.h, up: st.top.up - d, down: st.top.down - d };
    }
    const tall = (k) => (L[k].bot - L[k].top) * s + 16,
      h = mix(tall(i), tall(j), p) * st.open,
      b = this.bias,
      bend = b ? b * Math.max(0, 1 - Math.abs(u - this.biasAt) / 5) : 0,
      Y = st.within(mix(st.at(i, tall(i), H), st.at(j, tall(j), H), p) + bend, h, H);
    return {
      i,
      j,
      p,
      s,
      W,
      H,
      L,
      Y,
      h,
      up: Y - mix(L[i].bot, L[j].bot, p) * s,
      down: Y + h - mix(L[i].next, L[j].next, p) * s,
    };
  }
  follow(st) {
    if (this.gone || !st.top || !this.root.clientHeight) return;
    const g = (this.now = this.geometry(st)),
      { i, j, p, s, W, H, L, Y, h, up, down } = g,
      o = st.open,
      tx = st.tx - (st.W - W) / 2;
    const mid = (k) => mix(up, Y + h / 2 - ((L[k].top + L[k].bot) / 2) * s, o),
      low = mix(up, down, o),
      set = (l, from, to, org) => {
        const y = org + from * s,
          hh = (to - from) * s;
        l.hidden = hh <= 0 || y > H || y + hh < 0;
        if (l.hidden) return;
        l.style.transform = `translateY(${y}px)`;
        l.style.height = hh + "px";
        l.c.style.transform = `translate(${tx}px,${org - y}px) scale(${s})`;
      },
      [A, B, C, D] = this.leaves,
      end = st.page.p.height;
    set(A, 0, L[i].top, up);
    if (p) {
      set(B, L[i].top, L[j].top, mix(mid(i), up, p));
      set(C, L[j].top, L[j].next, mix(low, mid(j), p));
      set(D, L[j].next, end, low);
    } else {
      set(B, L[i].top, L[i].next, mid(i));
      C.hidden = true;
      set(D, L[i].next, end, low);
    }
    this.band.style.transform = `translateY(${Y}px)`;
    this.band.style.height = h + "px";
    this.band.style.opacity = o;
  }
  /* the screen place of a line's middle, for the tests of levelness */
  tap(e, target) {
    const { stage, page } = this.desk,
      key = target.closest?.("[data-key]")?.dataset.key,
      w = key && page.find(key),
      g = this.now;
    if (!g) return;
    if (w && this.desk.marking) return this.desk.mark(w);
    const y = e.clientY - this.root.getBoundingClientRect().top;
    if (w && w.it.line === stage.line) return this.desk.word(w);
    let k = w?.it.line;
    if (k === undefined) {
      const org = y < g.Y ? g.up : g.down,
        py = (y - org) / g.s;
      if (y >= g.Y && y <= g.Y + g.h) return;
      k = 0;
      g.L.forEach((l, i) => {
        if (Math.abs(l.c - py) < Math.abs(g.L[k].c - py)) k = i;
      });
      if (py < g.L[k].a - page.mh * 2 || py > g.L[k].b + page.mh * 2) return;
    }
    if (this.desk.beside()) this.desk.goTo(k, y + this.root.getBoundingClientRect().top);
    else {
      const tall = (g.L[k].bot - g.L[k].top) * g.s + 16;
      this.bias = y - tall / 2 - stage.at(k, tall, g.H);
      this.biasAt = k;
      stage.to(k);
    }
  }
  reread() {
    this.fill();
  }
}
