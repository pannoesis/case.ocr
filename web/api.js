/* Everything that goes to the server and comes from it. When it does not answer, this says so once and tries again by itself. */
export class Problem extends Error {
  constructor(words, code = 0, more = {}) {
    super(words);
    this.code = code;
    this.lost = code === 0;
    this.more = more;
  }
}
export const NO_LINE = "No connection. This was not done.";

export const line = { cut: false, me: null };
const ears = { paper: new Set(), line: new Set(), stranger: new Set(), again: new Set() };
export const on = (what, fn) => {
  ears[what].add(fn);
  return () => ears[what].delete(fn);
};
const tell = (what, v) => [...ears[what]].forEach((f) => f(v));

/* ---- is the server there? Two misses in a row and the strip appears; tries after 3, 6, 12, then every 30 seconds */
let misses = 0,
  tries = 0,
  timer = 0;
function missed() {
  misses++;
  if (misses < 2 && !line.cut) {
    clearTimeout(timer);
    timer = setTimeout(knock, 1200);
    return;
  }
  if (!line.cut) {
    line.cut = true;
    tries = 0;
    tell("line", true);
  }
  clearTimeout(timer);
  timer = setTimeout(knock, [3, 6, 12, 30][Math.min(tries++, 3)] * 1000);
}
function heard() {
  misses = 0;
  clearTimeout(timer);
  if (!line.cut) return;
  line.cut = false;
  tries = 0;
  tell("line", false);
  listen(true);
  tell("again");
}
async function knock() {
  try {
    await ask("/api/me");
    if (stream?.readyState === 2) listen(true);
  } catch {}
}
addEventListener("online", () => knock());
addEventListener("offline", () => {
  misses = 1;
  missed();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) return;
  if (line.cut || !stream || stream.readyState === 2) knock();
});

const ours = (r) => (r.headers.get("content-type") || "").includes("json");
/* asks for JSON; a refusal comes as a Problem with the server's own words */
export async function ask(path, { method = "GET", json, signal } = {}) {
  let r;
  try {
    r = await fetch(path, {
      method,
      signal,
      headers: json ? { "Content-Type": "application/json" } : undefined,
      body: json && JSON.stringify(json),
      cache: "no-store",
    });
  } catch (e) {
    if (e.name === "AbortError") throw e;
    missed();
    throw new Problem(NO_LINE);
  }
  if (!ours(r)) {
    missed();
    throw new Problem(NO_LINE);
  } // the tunnel's own page, not the server
  let v;
  try {
    v = await r.json();
  } catch {
    missed();
    throw new Problem(NO_LINE);
  }
  heard();
  if (r.status === 401) tell("stranger", v);
  if (!r.ok) throw new Problem(v.error || "This did not work. Try again.", r.status, v);
  return v;
}
/* a file from the server: {blob, name} */
export async function fetchFile(path) {
  let r;
  try {
    r = await fetch(path, { cache: "no-store" });
  } catch {
    missed();
    throw new Problem(NO_LINE);
  }
  if (
    (r.ok && r.headers.has("content-disposition")) ||
    (r.ok && /^image\//.test(r.headers.get("content-type") || ""))
  ) {
    let blob;
    try {
      blob = await r.blob();
    } catch {
      missed();
      throw new Problem(NO_LINE);
    }
    heard();
    const m = /filename\*=UTF-8''([^;]+)/.exec(r.headers.get("content-disposition") || "");
    return { blob, name: m ? decodeURIComponent(m[1]) : "paper" };
  }
  if (!ours(r)) {
    missed();
    throw new Problem(NO_LINE);
  }
  const v = await r.json().catch(() => ({}));
  heard();
  if (r.status === 401) tell("stranger", v);
  throw new Problem(v.error || "This did not work. Try again.", r.status, v);
}
/* hands a file in; told(sent, all) as the bytes go */
export function send(file, name, told) {
  return new Promise((ok, no) => {
    const x = new XMLHttpRequest();
    x.open("POST", "/api/papers?name=" + encodeURIComponent(name));
    x.setRequestHeader("Content-Type", "application/octet-stream");
    x.upload.onprogress = (e) => told?.(e.loaded, e.lengthComputable ? e.total : file.size);
    x.onload = () => {
      let v;
      try {
        v = JSON.parse(x.responseText);
      } catch {
        missed();
        return no(new Problem("It did not arrive."));
      }
      heard();
      if (x.status === 401) tell("stranger", v);
      x.status === 200 ? ok(v.id) : no(new Problem(v.error || "It did not arrive.", x.status, v));
    };
    x.onerror = x.ontimeout = () => {
      missed();
      no(new Problem("It did not arrive."));
    };
    x.send(file);
  });
}

/* ---- what changes on the server, as it happens */
let stream,
  broke = false;
export function listen(anew) {
  if (stream && !anew && stream.readyState !== 2) return;
  stream?.close();
  const s = (stream = new EventSource("/api/events"));
  s.onopen = () => {
    heard();
    if (broke) {
      broke = false;
      tell("again");
    }
  };
  s.onmessage = (e) => {
    heard();
    try {
      tell("paper", JSON.parse(e.data));
    } catch {}
  };
  s.onerror = () => {
    if (s !== stream) return;
    broke = true;
    if (document.hidden) return;
    missed();
  };
}
export function hush() {
  stream?.close();
  stream = null;
}
/* A page that is left, or lies hidden for a minute, gives its line back: a browser has only a few to one address, and the pages left behind would use them all. */
let away = 0;
const rest = () => {
    if (!stream) return;
    hush();
    broke = true;
    away = 2;
  },
  back = () => {
    clearTimeout(timerAway);
    if (away === 2) listen(true);
    away = 0;
  };
let timerAway = 0;
addEventListener("pagehide", rest);
addEventListener("pageshow", (e) => {
  if (e.persisted) back();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    clearTimeout(timerAway);
    timerAway = setTimeout(rest, 60000);
  } else back();
});

export const url = {
  picture: (id, n, w) => `/api/papers/${id}/picture/${n}${w ? "?w=" + w : ""}`,
  original: (id, n, w) => `/api/papers/${id}/original/${n}${w ? "?w=" + w : ""}`,
};
