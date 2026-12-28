/* The six downloads. Each is made on the server from the whole paper, with the corrections in it. */
import { el, btn, sheet, say, many, onDevice, keepOnDevice } from "./ui.js";
import { fetchFile } from "./api.js";
const KINDS = [
  ["pdf", "PDF to search", "The paper itself. Its words can be found and copied."],
  ["docx", "Word", "To edit. Text, questions and tables."],
  ["xlsx", "Excel", "Tables, questions and amounts, each in columns."],
  ["txt", "Text", "Only the words."],
  ["md", "Markdown", "The words, with headings and tables."],
  ["json", "JSON", "Everything, with places and doubt."],
];
export function saveFile(blob, name) {
  const a = el("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
}
/* where: {id, entry, page?}; the button it hangs under on a wide screen */
export function downloads(where, under) {
  const { id, entry } = where,
    open = () => (where.page && entry.count <= 1 ? where.page.left : where.entry.unsure + where.entry.unread),
    left = open(),
    marks = el("input"),
    off = el("p", "soft marks-off", "Doubtful words will look like the others. JSON still says which they are."),
    list = el("div", "way-list");
  marks.type = "checkbox";
  marks.checked = onDevice("marks") !== "0";
  const turn = () => {
    off.hidden = marks.checked || !left;
  };
  marks.onchange = () => {
    keepOnDevice("marks", marks.checked ? 1 : 0);
    turn();
  };
  turn();
  for (const [kind, name, what] of KINDS) {
    const note = el("span", "", what),
      b = btn("way way-tall");
    b.append(el("b", "", name), note);
    b.dataset.needs = "";
    b.dataset.kind = kind;
    b.onclick = async () => {
      if (b.ariaBusy === "true") return;
      b.ariaBusy = "true";
      note.textContent = "Making the file";
      note.className = "busy";
      try {
        const f = await fetchFile(`/api/papers/${id}/export?as=${kind}&marks=${marks.checked ? 1 : 0}`);
        saveFile(f.blob, f.name);
        note.className = "";
        note.textContent = `${f.name}, ${size(f.blob.size)}`;
      } catch (e) {
        note.className = "bad";
        note.textContent = e.lost ? "No connection. Nothing was made." : e.message;
      }
      b.ariaBusy = "false";
    };
    list.append(b);
  }
  const e = where.entry,
    d = sheet(
      "Download",
      el(
        "p",
        "sheet-say",
        !e.done
          ? "Nothing is read yet."
          : left
            ? `${many(left, "word is", "words are")} still to be checked. Your corrections are used.`
            : e.fixed || where.page?.p.fixed
              ? "No doubtful words are left."
              : "No doubtful words were found.",
      ),
      e.done && e.done < e.count
        ? el("p", "sheet-say", `${e.done} of ${e.count} pages are read. The file will hold those.`)
        : null,
      list,
      el("label", "switch", marks, el("span", "", "Mark doubtful words in the file")),
      off,
    );
  if (under && innerWidth >= 1000) {
    const r = under.getBoundingClientRect(),
      up = r.top > innerHeight / 2;
    d.classList.add("hang");
    d.style.left = Math.max(12, Math.min(innerWidth - 392, r.right - 380)) + "px";
    if (up) d.style.bottom = innerHeight - r.top + 8 + "px";
    else d.style.top = r.bottom + 6 + "px";
  }
}
export const size = (n) =>
  n < 1e4
    ? `${Math.max(0.1, n / 1024).toFixed(1)} KB`
    : n < 1048576
      ? `${Math.round(n / 1024)} KB`
      : `${(n / 1048576).toFixed(n < 1e7 ? 1 : 0)} MB`;
