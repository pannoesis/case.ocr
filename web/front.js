/* The first screen: what this does, shown on a real sample, ten papers to open, and where the code and the results are. */
import { el, icon, calm, say, many } from "./ui.js";
import { ask, on } from "./api.js";

const CODE = "https://github.com/pannoesis/case.ocr";
/* the first sample, as it was read: where each line stands on the picture, in hundredths, and what the reader made of it */
const LINES = [
  [4.1, 7, 53.1, "ቀን 26/12/2019"],
  [12.8, 6.5, 4.1, "ለየምሳሌ ከተማ አስተዳደር"],
  [45.3, 7, 9.4, "ከላይ በርእሱ እንደተጠቀሰው ዝም"],
  [53.6, 7.3, 3.7, "ብሎ ቁጭ ማለት ነው ወደ ዓመት ገደማ"],
  [61.7, 7.4, 3.7, "ቁጭ ብሏል ይወጣል በቃ፣ ሌሎቹ"],
  [69.5, 7.9, 3.6, "መንስዔዎች አታዉግዟቸዉ በቼክ"],
];
const link = (text, href) => {
  const a = el("a", "", text);
  a.href = href;
  if (href.startsWith("http")) a.rel = "noopener";
  return a;
};

/* handwriting, and the slip that goes from line to line with the reading on it */
export function demo() {
  const pic = el("img"),
    slip = el("p", "demo-slip"),
    box = el("figure", "demo", pic, slip);
  pic.src = "/front/letter.jpg";
  pic.width = 1190;
  pic.height = 740;
  pic.alt = "A letter written by hand in Amharic";
  slip.lang = "am";
  let i = 0,
    timer;
  const to = (n) => {
    i = n % LINES.length;
    const [y, h, x, text] = LINES[i];
    slip.style.setProperty("--y", y + h + "%");
    slip.style.setProperty("--x", x + "%");
    slip.textContent = text;
  };
  to(0);
  if (!calm()) timer = setInterval(() => document.hidden || to(i + 1), 2600);
  box.addEventListener("click", () => to(i + 1));
  box.end = () => clearInterval(timer);
  return box;
}

export function hero(name, limits, ways) {
  const note = limits.hours
    ? `Free to try, with no account. Only this browser can open your papers, and they are deleted after ${limits.hours} hours. Up to ${limits.pages} pages and ${Math.round(limits.file / 1048576)} MB a file.`
    : "This device is let in. Papers are kept until you delete them.";
  return el(
    "section",
    "hero",
    el(
      "div",
      "hero-say",
      el("h2", "", "Amharic paper, read into text you can use"),
      el(
        "p",
        "hero-lead",
        "Letters, forms, receipts and records, written by hand or printed. Each line is shown beside the original, and the words the reader is unsure of are marked for you.",
      ),
      ways,
      el("p", "hero-note", note),
    ),
  );
}

/* ten papers read before: opening one makes a copy of your own, to correct and download */
export function samples(open) {
  const grid = el("div", "samples-grid"),
    part = el("section", "part", el("h2", "", "Or open one of these"), grid);
  part.id = "samples";
  part.hidden = true;
  ask("/api/samples").then(
    (v) => {
      part.hidden = !v.samples.length;
      grid.append(
        ...v.samples.map((s) => {
          const pic = el("img"),
            b = el("button", "sample", el("span", "sample-pic", pic), el("b", "", s.title), el("span", "", s.note));
          b.type = "button";
          b.dataset.needs = "";
          pic.src = `/api/samples/${s.id}/picture`;
          pic.alt = "";
          pic.loading = "lazy";
          pic.onload = () => b.toggleAttribute("data-lies", pic.naturalWidth > pic.naturalHeight);
          b.onclick = async () => {
            if (grid.dataset.busy) return;
            grid.dataset.busy = "1";
            b.setAttribute("aria-busy", "true");
            try {
              open((await ask("/api/samples/" + s.id, { method: "POST" })).id);
            } catch (e) {
              say(e.message);
            }
            b.removeAttribute("aria-busy");
            delete grid.dataset.busy;
          };
          return b;
        }),
      );
    },
    () => {},
  );
  return part;
}

export function rest() {
  const get = [
      ["Text", "the lines in reading order"],
      ["Word", "headings, tables and fields you can edit"],
      ["Excel", "every table, with numbers as numbers"],
      ["PDF", "your own page, now searchable"],
      ["JSON", "each word, its place and how sure it is"],
    ],
    dl = el("dl", "gets", ...get.map(([a, b]) => el("div", "", el("dt", "", a), el("dd", "", b))));
  return [
    el("section", "part", el("h2", "", "What you get back"), dl),
    el(
      "section",
      "part why",
      el("h2", "", "Why this exists"),
      el(
        "p",
        "",
        "Much of what Ethiopia has written is on paper: in files, registers and letters that no search can find and no language model has read. Amharic has its own script of more than 260 letters, and general readers still get most of its handwriting wrong. CaseOCR is open research on closing that gap with small models and little data.",
      ),
      el("p", "", link("Method, data and results", CODE + "#readme")),
    ),
    el(
      "footer",
      "page-foot",
      el(
        "p",
        "",
        "Built on ",
        link("Indra OCR by Datalab", "https://github.com/datalab-to/indra-ocr"),
        ", with our own Amharic models. Using this page means accepting the ",
        link("model licence and its rules of use", "/licence.txt"),
        ". Handwriting in the samples comes from the ",
        link("Fidel dataset", "https://huggingface.co/datasets/upanzi/fidel-dataset"),
        " (CC BY 4.0); names and numbers are invented.",
      ),
      el("p", "", link("Code on GitHub", CODE)),
    ),
  ];
}
