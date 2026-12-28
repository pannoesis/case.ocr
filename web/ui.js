/* Small pieces every screen uses: elements, buttons, icons, sheets, the short message, dates, light and dark. */
export const el = (tag, cls, ...kids) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  e.append(...kids.flat().filter((k) => k != null && k !== false));
  return e;
};
export const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
export const mix = (a, b, p) => a + (b - a) * p;
export const median = (a) => {
  const s = [...a].sort((x, y) => x - y);
  return s.length ? s[s.length >> 1] : 0;
};
export const calm = () => matchMedia("(prefers-reduced-motion:reduce)").matches;
export const many = (n, one, more) => `${n} ${n === 1 ? one : more}`;
export const wide = () => innerWidth >= 1000;
export const lying = () => innerWidth > 640 && innerWidth < 1000 && innerHeight < 500;
export const keepOnDevice = (k, v) => {
  try {
    v === undefined ? 0 : localStorage.setItem(k, v);
  } catch {}
};
export const onDevice = (k) => {
  try {
    return localStorage.getItem(k);
  } catch {
    return null;
  }
};

const PATHS = {
  back: "M15 5l-7 7 7 7",
  next: "M9 5l7 7-7 7",
  up: "M5 15l7-7 7 7",
  low: "M5 9l7 7 7-7",
  down: "M12 4v11m-5-4.500L12 15.500l5-5M5 20h14",
  more: "M5 12h.01M12 12h.01M19 12h.01",
  cam: "M4 8h3.500L9 5.500h6L16.500 8H20v11H4zM12 16.500a3.300 3.300 0 100-6.600 3.300 3.300 0 000 6.600",
  file: "M6 3h8l4 4v14H6zM14 3v4h4",
  x: "M6 6l12 12M18 6L6 18",
  ok: "M4.500 12.500l5 5L19.500 7",
  pen: "M5 19l1-4.200L16.200 4.600l3.200 3.200L9.200 18zM14 6.800l3.200 3.200",
  key: "M3 7h18v10H3zM7 14h10M7 10.500h.01M12 10.500h.01M17 10.500h.01",
  add: "M12 5v14M5 12h14",
  glass: "M10.500 17a6.500 6.500 0 100-13 6.500 6.500 0 000 13zM15.500 15.500L21 21",
  dark: "M20 14.500A8.500 8.500 0 019.500 4 8.500 8.500 0 1020 14.500z",
  light:
    "M12 16.500a4.500 4.500 0 100-9 4.500 4.500 0 000 9zM12 2.500v2M12 19.500v2M2.500 12h2M19.500 12h2M5.300 5.300l1.400 1.400M17.300 17.300l1.400 1.400M18.700 5.300l-1.400 1.400M6.700 17.300l-1.400 1.400",
};
const NS = "http://www.w3.org/2000/svg";
export function icon(n) {
  const s = document.createElementNS(NS, "svg"),
    p = document.createElementNS(NS, "path");
  s.setAttribute("viewBox", "0 0 24 24");
  s.setAttribute("class", "icon icon-" + n);
  s.setAttribute("aria-hidden", "true");
  p.setAttribute("d", PATHS[n]);
  s.append(p);
  return s;
}
export const btn = (cls, label, fn, ic) => {
  const b = el("button", cls, ic && icon(ic), label && el("span", "", label));
  b.type = "button";
  if (fn) b.onclick = fn;
  return b;
};
export const icoBtn = (label, ic, fn, cls = "ico") => {
  const b = btn(cls, "", fn, ic);
  b.setAttribute("aria-label", label);
  b.title = label;
  return b;
};

/* one short message at a time; it may carry one thing to do */
let sayTimer;
export function say(text, act, fn) {
  const box = document.getElementById("say");
  box.replaceChildren(el("span", "", text));
  if (act)
    box.append(
      btn("text", act, () => {
        box.hidden = true;
        fn();
      }),
    );
  box.hidden = false;
  clearTimeout(sayTimer);
  sayTimer = setTimeout(() => (box.hidden = true), act ? 6500 : 3600);
}

/* a sheet from below; on a wide screen a panel. The focus goes back to where it was. */
export function sheet(title, ...kids) {
  const was = document.activeElement,
    d = el(
      "dialog",
      "low-sheet",
      el(
        "header",
        "",
        el("h2", "", title),
        icoBtn("Close", "x", () => d.close()),
      ),
      ...kids,
    );
  d.setAttribute("aria-label", title);
  d.onclose = () => {
    d.remove();
    d.closed?.();
    was?.isConnected && was.focus({ preventScroll: true });
  };
  d.onclick = (e) => {
    if (e.target === d) d.close();
  };
  document.body.append(d);
  d.showModal();
  return d;
}
export function way(name, what, fn) {
  const b = btn("way", "", fn);
  b.append(el("b", "", name));
  if (what) b.append(el("span", "", what));
  return b;
}

/* asks before something is gone, or for a name */
export function askName(title, value) {
  return new Promise((ok) => {
    const f = el("input", "typed typed-ui");
    f.value = value;
    f.setAttribute("aria-label", title);
    f.maxLength = 180;
    f.enterKeyHint = "done";
    f.autocomplete = "off";
    let out = null;
    const keep = () => {
      const v = f.value.trim();
      if (!v) return f.focus();
      out = v;
      d.close();
    };
    f.onkeydown = (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        keep();
      }
    };
    const d = sheet(
      title,
      el(
        "div",
        "sheet-in",
        f,
        el(
          "div",
          "two",
          btn("second", "Cancel", () => d.close()),
          btn("main", "Keep it", keep, "ok"),
        ),
      ),
    );
    d.closed = () => ok(out);
    f.focus();
    f.select();
  });
}
export function askDelete() {
  return new Promise((ok) => {
    let out = false;
    const d = sheet(
      "Delete this paper?",
      el("p", "sheet-say", "The paper, its reading and your corrections are removed for good."),
      el(
        "div",
        "sheet-in",
        el(
          "div",
          "two",
          btn("second second-doubt", "Delete", () => {
            out = true;
            d.close();
          }),
          btn("main", "Keep it", () => d.close()),
        ),
      ),
    );
    d.closed = () => ok(out);
    d.querySelector(".main").focus();
  });
}

/* ---- light and dark: the device's own until the person chooses */
const media = matchMedia("(prefers-color-scheme:dark)");
export const isDark = () => document.documentElement.dataset.look === "dark";
function tint() {
  document.querySelector("meta[name=theme-color]").content = isDark() ? "#262f42" : "#e9eded";
}
export function turnLook() {
  const v = isDark() ? "light" : "dark";
  document.documentElement.dataset.look = v;
  keepOnDevice("look", v);
  tint();
  dispatchEvent(new Event("look"));
}
{
  const own = () =>
      ["dark", "light"].includes(onDevice("look")) ? onDevice("look") : media.matches ? "dark" : "light",
    set = () => {
      document.documentElement.dataset.look = own();
      tint();
    };
  set();
  media.addEventListener("change", () => {
    set();
    dispatchEvent(new Event("look"));
  });
}

/* ---- dates as people say them */
const two = (n) => String(n).padStart(2, "0"),
  MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
export function when(iso) {
  const d = new Date(iso),
    now = new Date(),
    day = (x) => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime(),
    ago = Math.round((day(now) - day(d)) / 864e5),
    t = `${two(d.getHours())}:${two(d.getMinutes())}`;
  if (isNaN(d)) return "";
  if (ago === 0) return "Today " + t;
  if (ago === 1) return "Yesterday " + t;
  return `${d.getDate()} ${MONTHS[d.getMonth()]}${d.getFullYear() === now.getFullYear() ? "" : " " + d.getFullYear()}`;
}
/* a file's name without its kind, as people say it */
export const plainName = (n) => n.replace(/\.(pdf|jpe?g|png|tiff?|webp|heic|heif|gif|bmp)$/i, "") || n;
export const stamp = (d = new Date()) =>
  `${d.getDate()} ${MONTHS[d.getMonth()]} ${two(d.getHours())}:${two(d.getMinutes())}`;
