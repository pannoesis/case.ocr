/* The picture of one page: a small one first so that something shows, larger ones when they are needed, and enlarged pieces with firmer ink.
   A page that is no longer shown gives its pictures back. */
import { url, fetchFile } from "./api.js";
import { clamp } from "./ui.js";
export class Picture {
  constructor(id, n, given = false) {
    Object.assign(this, {
      id,
      n,
      given,
      w: 0,
      img: null,
      src: "",
      ears: new Set(),
      pieces: new Map(),
      wanted: 0,
      gone: false,
    });
  }
  /* asks for at least this width; the exchange happens only when the new one is ready to be drawn */
  want(w) {
    if (this.gone || w <= this.wanted) return this.job;
    this.wanted = w;
    return (this.job = this.fetch(w));
  }
  async fetch(w) {
    try {
      const { blob } = await fetchFile((this.given ? url.original : url.picture)(this.id, this.n, w)),
        src = URL.createObjectURL(blob),
        img = new Image();
      img.src = src;
      try {
        await img.decode();
      } catch {
        URL.revokeObjectURL(src);
        return;
      }
      if (this.gone || img.naturalWidth < (this.img?.naturalWidth || 0)) return URL.revokeObjectURL(src);
      const old = this.src;
      this.src = src;
      this.img = img;
      this.w = w;
      this.pieces.clear();
      await Promise.all([...this.ears].map((f) => f(this)));
      if (old) setTimeout(() => URL.revokeObjectURL(old), 400);
    } catch {
      if (this.wanted === w) this.wanted = this.w;
    }
  }
  free() {
    this.gone = true;
    this.ears.clear();
    this.pieces.clear();
    if (this.src) URL.revokeObjectURL(this.src);
    this.img = null;
    this.src = "";
  }

  /* a piece of the page, x y w h in the page's own dots: grey, a little calmer, the paper light and the ink dark */
  piece(x, y, w, h, pageW) {
    const key = [x, y, w, h].map((v) => v.toFixed(1)).join();
    let c = this.pieces.get(key);
    if (c) {
      this.pieces.delete(key);
      this.pieces.set(key, c);
      return c.parentNode ? copy(c) : c;
    }
    c = document.createElement("canvas");
    if (!this.img) return c;
    const k = this.img.naturalWidth / pageW,
      sx = Math.round(x * k),
      sy = Math.round(y * k),
      W = clamp(Math.round(w * k), 1, 4000),
      H = clamp(Math.round(h * k), 1, 2000);
    c.width = W;
    c.height = H;
    const g = c.getContext("2d", { willReadFrequently: true });
    g.fillStyle = "#e0e2e2";
    g.fillRect(0, 0, W, H);
    g.drawImage(this.img, sx, sy, W, H, 0, 0, W, H);
    firm(g, W, H);
    this.pieces.set(key, c);
    if (this.pieces.size > 40) this.pieces.delete(this.pieces.keys().next().value);
    return c;
  }
}
const copy = (c) => {
  const d = document.createElement("canvas");
  d.width = c.width;
  d.height = c.height;
  d.getContext("2d").drawImage(c, 0, 0);
  return d;
};
function firm(g, W, H) {
  const im = g.getImageData(0, 0, W, H),
    D = im.data,
    n = W * H,
    a = new Uint8Array(n),
    hist = new Uint32Array(256);
  for (let i = 0; i < n; i++) a[i] = (D[i * 4] * 77 + D[i * 4 + 1] * 150 + D[i * 4 + 2] * 29) >> 8;
  const o = new Uint8Array(n);
  for (let y = 0; y < H; y++) {
    const u = Math.max(0, y - 1) * W,
      m = y * W,
      l = Math.min(H - 1, y + 1) * W;
    for (let x = 0; x < W; x++) {
      const p = x ? x - 1 : 0,
        q = x < W - 1 ? x + 1 : x,
        v =
          ((a[u + p] + a[u + x] + a[u + q] + a[m + p] + a[m + x] + a[m + q] + a[l + p] + a[l + x] + a[l + q]) / 9) | 0;
      o[m + x] = v;
      hist[v]++;
    }
  }
  const at = (f) => {
      let s = 0;
      for (let v = 0; v < 256; v++) {
        s += hist[v];
        if (s >= f * n) return v;
      }
      return 255;
    },
    hi = at(0.7),
    lo = at(0.02),
    flat = hi - lo < 14,
    k = flat ? 1 : 1 / (hi - lo),
    T = new Uint8ClampedArray(256);
  for (let v = 0; v < 256; v++) T[v] = flat ? v : 26 + (v - lo) * k * (224 - 26);
  for (let i = 0; i < n; i++) {
    const v = T[o[i]];
    D[i * 4] = v;
    D[i * 4 + 1] = D[i * 4 + 2] = Math.min(255, v + (v > 200 ? 2 : 0));
    D[i * 4 + 3] = 255;
  }
  g.putImageData(im, 0, 0);
}
