/* What the reader found, turned into lines a person checks one after another. No drawing here.
   The page comes from the server with the corrections in it: a word is [text, sure], a corrected one [text, 1, what was read]. */
import { clamp, median } from "./ui.js";
export const UNSURE = 0.8;
const written = (t) => /[\p{L}\p{N}]/u.test(t);
export const isFidel = (t) => /[\u1200-\u139f\u2d80-\u2ddf\uab00-\uab2f]/.test(t);
const fromRight = (t) => (t.match(/[\u0590-\u08ff]/g) || []).length > (t.match(/\p{L}/gu) || []).length / 2;

export class Page {
  constructor(p) {
    Object.assign(this, { p, items: [], lines: [] });
    p.blocks.forEach((b, bi) => this.block(b, bi));
    this.group();
  }
  block(b, bi) {
    let k = 0;
    const add = (runs, kind, more) =>
      (runs || []).forEach((r) => this.items.push(this.item(r, bi, r.run ?? k, kind, more, k++)));
    if (b.type === "table")
      (b.cells || []).forEach((c, ci) =>
        add(c.runs, c.row < (b.head || 0) ? "head" : "cell", { cell: ci, col: c.col, cols: c.cols || 1, row: c.row }),
      );
    else if (b.type === "field") {
      add(b.number, "number");
      add(b.label, "label");
      add(b.second, "second");
      add(b.answer, "answer");
      (b.options || []).forEach((o, oi) => {
        if (o.box) this.items.push({ tick: true, on: o.on, box: o.box, b: bi, words: [], kind: "tick", option: oi });
        add(o.runs, "option", { option: oi });
      });
    } else add(b.runs, b.type);
  }
  item(r, b, run, kind, more) {
    const it = {
        b,
        run,
        kind,
        box: r.box,
        unread: r.unread,
        as: r.as,
        sign: r.sign,
        wrong: r.wrong,
        fixed: r.fixed,
        bold: kind === "heading" || kind === "head",
        ...more,
      },
      at = r.at?.length === r.words.length ? r.at : null;
    if (r.unread || r.as)
      it.words = [
        {
          t: "",
          c: 0,
          unread: !r.as,
          as: r.as,
          was: r.as ? "" : undefined,
          key: `${b}.${run}.u`,
          a: r.box[0],
          b: r.box[2],
          it,
        },
      ];
    else {
      it.words = r.words.map(([t, c, was], w) => ({
        t,
        c,
        was,
        w,
        key: `${b}.${run}.${w}`,
        a: at ? at[w][0] : r.box[0],
        b: at ? at[w][1] : r.box[2],
        it,
      }));
      if (r.words.length > 1 && fromRight(r.text || "")) {
        it.rtl = true;
        const len = it.words.map((w) => w.t.length + 0.6),
          all = len.reduce((s, v) => s + v, -0.6),
          W = r.box[2] - r.box[0];
        let x = r.box[2];
        it.words.forEach((w, i) => {
          w.b = x;
          w.a = x - ((len[i] - 0.6) / all) * W;
          x = w.a - (0.6 / all) * W;
        });
      }
      it.words = it.words.filter((w) => w.t); // a word taken out keeps its number and is not drawn
    }
    return it;
  }
  /* marked as wrong by a person: the word itself, its piece, or the whole question */
  bad(w) {
    const v = w.it.wrong;
    return v === true || !!v?.includes?.(w.w);
  }
  /* '' read, doubt, unread, ok (seen by a person), wrong (marked by a person); what stands on a line for a signature is nothing to check */
  state(w) {
    return this.bad(w)
      ? "wrong"
      : w.it.sign
        ? ""
        : w.unread
          ? "unread"
          : w.was !== undefined
            ? "ok"
            : w.c < UNSURE && written(w.t)
              ? "doubt"
              : "";
  }
  open(w) {
    const s = this.state(w);
    return s === "doubt" || s === "unread";
  }
  group() {
    const mh = (this.mh =
      median(this.items.filter((i) => i.words.length && !i.unread).map((i) => i.box[3] - i.box[1])) || 20);
    const v = (i) => {
      const [, a, , b] = i.box,
        c = (a + b) / 2,
        h = Math.min(b - a, mh * 1.7) / 2;
      return [c - h, c + h, c];
    };
    for (const it of this.items.filter((i) => i.words.length || i.tick).sort((a, b) => v(a)[2] - v(b)[2])) {
      const [a, b, c] = v(it),
        l = this.lines.at(-1),
        over = l ? Math.min(b, l.b) - Math.max(a, l.a) : -1;
      const below =
        l &&
        l.items.some(
          (o) =>
            Math.min(o.box[2], it.box[2]) - Math.max(o.box[0], it.box[0]) > 6 &&
            Math.abs(v(o)[2] - c) > 0.5 * Math.min(o.box[3] - o.box[1], it.box[3] - it.box[1]),
        ); // one stands under the other
      if (l && !below && Math.abs(c - l.c) < mh * 0.62 && over > 0.4 * Math.min(b - a, l.b - l.a)) {
        l.items.push(it);
        l.a = Math.min(l.a, a);
        l.b = Math.max(l.b, b);
        l.c = l.items.reduce((s, i) => s + v(i)[2], 0) / l.items.length;
      } else this.lines.push({ items: [it], a, b, c });
    }
    const pad = mh * 0.32,
      H = this.p.height;
    this.lines.forEach((l, i) => {
      l.i = i;
      l.items.sort((x, y) => x.box[0] - y.box[0]);
      l.items.forEach((x) => (x.line = i));
      const u = this.lines[i - 1],
        n = this.lines[i + 1],
        room = (d) => Math.max(0, Math.min(pad, d / 2)); // tight rows: half the white between them, and never into the ink
      l.top = Math.max(0, l.a - (u ? room(l.a - u.b) : pad));
      l.bot = Math.min(H, l.b + (n ? room(n.a - l.b) : pad));
      l.x0 = Math.min(...l.items.map((x) => x.box[0]));
      l.x1 = Math.max(...l.items.map((x) => x.box[2]));
      l.mh = median(l.items.filter((x) => !x.tick && !x.unread).map((x) => x.box[3] - x.box[1])) || mh;
      l.words = l.items.flatMap((x) => x.words);
      const t = l.items[0];
      l.table = t.cell !== undefined && l.items.every((x) => x.cell !== undefined && x.b === t.b) ? t.b : null;
    });
    /* where the lower part of the paper begins once line i has gone up: never past the ink of the next line */
    this.lines.forEach((l, i) => {
      const n = this.lines[i + 1];
      l.next = n ? Math.min(l.bot, n.top) : l.bot;
      l.cut = l.table === null && l.items.some((x) => !x.tick && x.box[3] - l.next > (x.box[3] - x.box[1]) * 0.3);
    }); // cut: its writing reaches into the next line
    if (this.lines.length) {
      this.x0 = Math.min(...this.lines.map((l) => l.x0));
      this.x1 = Math.max(...this.lines.map((l) => l.x1));
    }
    this.words = this.lines.flatMap((l) => l.words);
    this.dense = this.words.filter((w) => this.state(w) === "doubt").length > 0.4 * this.words.length;
  }
  /* where a page is opened first: its first line with a word in it, not a stamp or the edge of the paper */
  get start() {
    return Math.max(
      0,
      this.lines.findIndex((l) => l.words.some((w) => !w.unread && !w.as && /[\p{L}\p{N}]{2}/u.test(w.t))),
    );
  }
  get left() {
    return this.words.filter((w) => this.open(w)).length;
  }
  find(key) {
    return this.words.find((w) => w.key === key);
  }
  /* the next word to look at after this one, round to the start again */
  after(from, line = 0) {
    const W = this.words,
      n = W.length;
    let k = from ? W.findIndex((w) => w.key === from.key) : -1;
    if (k < 0) k = W.findIndex((w) => w.it.line >= line) - 1;
    for (let i = 1; i <= n; i++) {
      const w = W[(k + i + 2 * n) % n];
      if (this.open(w) && w.key !== from?.key) return w;
    }
    return null;
  }
}

/* the same page with a correction in it, before the server has answered: what it will say */
export function withFix(p, op) {
  if ("wrong" in op) return withMark(p, op);
  const { block, run, word, text, as } = op,
    b = p.blocks[block],
    runs =
      b.type === "field"
        ? ["number", "label", "second", "answer"]
            .flatMap((k) => b[k] || [])
            .concat((b.options || []).flatMap((o) => o.runs))
        : b.type === "table"
          ? b.cells.flatMap((c) => c.runs)
          : b.runs;
  const was = runs.find((r, i) => (r.run ?? i) === run),
    now = { ...was, unread: false, fixed: true, read: was.read ?? was.text, wrong: undefined };
  if (word !== undefined && Array.isArray(was.wrong)) now.wrong = was.wrong.filter((i) => i !== word);
  if (as) {
    now.as = as;
    now.words = [];
    now.at = null;
  } else if (word === undefined) {
    now.words = text
      .split(/\s+/)
      .filter(Boolean)
      .map((t, i) => [t, 1, i ? "" : was.text]);
    now.at = null;
  } else now.words = was.words.map((w, i) => (i === word ? [text, 1, w[2] ?? w[0]] : w));
  now.text = now.words
    .map((w) => w[0])
    .filter(Boolean)
    .join(" ");
  const put = (L) => L.map((r) => (r === was ? now : r)),
    c = { ...b };
  if (b.type === "field") {
    for (const k of ["number", "label", "second", "answer"]) c[k] = put(b[k] || []);
    c.options = (b.options || []).map((o) => ({ ...o, runs: put(o.runs) }));
  } else if (b.type === "table") c.cells = b.cells.map((x) => ({ ...x, runs: put(x.runs) }));
  else c.runs = put(b.runs);
  if (c.wrong) unmarked(c);
  return { ...p, blocks: p.blocks.map((x, i) => (i === block ? c : x)) };
}
const unmarked = (c) => {
  delete c.wrong;
  c.answer = c.answer.map((r) => ({ ...r, wrong: undefined }));
};
function withMark(p, { block, run, word, wrong }) {
  const blocks = structuredClone(p.blocks),
    b = blocks[block];
  if (run === undefined) {
    if (!wrong) unmarked(b);
    else {
      b.wrong = true;
      b.answer.forEach((r) => (r.wrong = true));
    }
  } else {
    const runs = [
        ...["number", "label", "second", "answer", "runs"].flatMap((k) => b[k] || []),
        ...(b.options || []).flatMap((o) => o.runs),
        ...(b.cells || []).flatMap((c) => c.runs),
      ],
      r = runs.find((r, i) => (r.run ?? i) === run);
    if (word === undefined) r.wrong = wrong;
    else {
      const others = (Array.isArray(r.wrong) ? r.wrong : []).filter((i) => i !== word);
      r.wrong = wrong ? [...others, word] : others;
    }
  }
  return { ...p, blocks, wrong: Math.max(0, (p.wrong || 0) + (wrong ? 1 : -1)) };
}

/* ---- widths and heights of type */
const pen = document.createElement("canvas").getContext("2d"),
  READING = '"Case Reading","Case Reading Latin",serif',
  widths = new Map();
export function wideOf(t, px, bold) {
  const k = (bold ? "b" : "n") + t;
  let w = widths.get(k);
  if (w === undefined) {
    pen.font = `${bold ? 700 : 400} 100px ${READING}`;
    w = pen.measureText(t).width;
    if (widths.size > 6000) widths.clear();
    widths.set(k, w);
  }
  return (w * px) / 100;
}
/* how tall the letters of a text are, as a part of their size */
export function tallOf(t) {
  pen.font = `400 100px ${READING}`;
  const m = pen.measureText(t);
  return clamp((m.actualBoundingBoxAscent + m.actualBoundingBoxDescent) / 100, 0.5, 1.1);
}
export const forgetWidths = () => widths.clear();

/* words wish to stand under their ink; they push each other aside only as far as they must */
export function settle(ws, lo, hi, gap) {
  let c = lo;
  for (const w of ws) {
    w.x = Math.max(w.want, c);
    c = w.x + w.w + gap;
  }
  c = hi;
  for (const w of [...ws].reverse()) {
    w.x = Math.min(w.x, c - w.w);
    c = w.x - gap;
  }
  c = lo;
  for (const w of ws) {
    w.x = Math.max(w.x, c);
    c = w.x + w.w + gap;
  }
}

/* what a field says when it has no answer to show */
export function fieldNote(b) {
  if (b.answer?.length && b.answer.every((r) => r.as === "nothing")) return "blank";
  if ((b.answer || []).some((r) => r.fixed)) return "";
  if (b.answer?.some((r) => r.sign)) return "signature";
  return b.blank ? "blank" : b.unclear && !b.answer.length ? "unclear" : "";
}
export const AS = { signature: "signature", nothing: "not writing" }; // what a person said of a piece that is not words
export const NOTE = { signature: "Signature", blank: "Left empty", unclear: "No answer seen" };

/* ---- Fidel is a table: a letter has seven forms side by side, and an eighth for some. Most slips are between them.
   ALIKE is a guess of the designer, from the shapes in print and in handwriting. TO BE LOOKED OVER BY AN AMHARIC READER. */
const ALIKE = {
  ሀ: "ሐኀ",
  ለ: "ሰሸ",
  ሐ: "ሀኀ",
  መ: "ወሠ",
  ሠ: "ሰመ",
  ሰ: "ለሸበ",
  ሸ: "ሰ",
  ቀ: "ተፈ",
  በ: "ሰከ",
  ተ: "ቸቀ",
  ቸ: "ተ",
  ኀ: "ሀነ",
  ነ: "ኘከ",
  ኘ: "ነ",
  አ: "ዐ",
  ከ: "ነበ",
  ወ: "ዐመ",
  ዐ: "ወአ",
  ዘ: "ዠ",
  ዠ: "ዘ",
  የ: "ደ",
  ደ: "የጀ",
  ጀ: "ደ",
  ጠ: "ጨ",
  ጨ: "ጠ",
  ጸ: "ፀ",
  ፀ: "ጸ",
  ፈ: "ቀ",
};
export function family(ch) {
  if (/^[0-9]$/.test(ch)) return { forms: [..."0123456789"], alike: [], figure: true };
  const c = ch.codePointAt(0);
  if (!(c >= 0x1200 && c < 0x1358)) return null;
  const base = c & ~7,
    order = c - base,
    is = (x) => /\p{L}/u.test(x),
    forms = Array.from({ length: 8 }, (_, i) => String.fromCodePoint(base + i)).filter(is);
  return {
    forms,
    alike: [...(ALIKE[String.fromCodePoint(base)] || "")]
      .map((q) => String.fromCodePoint((q.codePointAt(0) & ~7) + order))
      .filter(is),
    figure: false,
  };
}
