"""The app over HTTP. It listens on this computer only; from outside it is reached through the tunnel, and then only by a device that was let in,
or, when the app is open to visitors, by anyone: each finds their own papers and nobody else's."""

import gzip
import json
import queue
import re
import secrets
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlsplit

import doors
import limits
import say
from config import FILE, NAME, OPEN, PAGE, PORT, PUBLIC, SAMPLES, VISIT_FILE, VISIT_LIFE, VISIT_PAGES
from helper import Gone, Helper
from store import No, log, samples

LOCAL = (f"127.0.0.1:{PORT}", f"localhost:{PORT}")
OFFICE = "application/vnd.openxmlformats-officedocument."
KINDS = dict(
    txt="text/plain",
    md="text/markdown",
    json="application/json",
    docx=OFFICE + "wordprocessingml.document",
    xlsx=OFFICE + "spreadsheetml.sheet",
    pdf="application/pdf",
)
STATIC = dict(
    html="text/html",
    js="text/javascript",
    mjs="text/javascript",
    css="text/css",
    svg="image/svg+xml",
    png="image/png",
    jpg="image/jpeg",
    webp="image/webp",
    ico="image/x-icon",
    woff2="font/woff2",
    ttf="font/ttf",
    json="application/json",
    webmanifest="application/manifest+json",
    txt="text/plain",
)
GUARD = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; font-src 'self'; connect-src 'self'; manifest-src 'self'; worker-src 'self'; form-action 'none'; base-uri 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "X-Robots-Tag": "noindex, nofollow, noarchive, nosnippet",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Permissions-Policy": "camera=(self), microphone=(), geolocation=(), payment=(), usb=()",
    "Cloudflare-CDN-Cache-Control": "no-store",
}
PRIVATE = "private, no-store, no-transform"


class Body:
    """The rest of a request, counted."""

    def __init__(self, f, n):
        self.f, self.left = f, n

    def read(self, n):
        b = self.f.read(min(n, self.left))
        self.left -= len(b)
        return b


class Server(ThreadingHTTPServer):
    daemon_threads, request_queue_size, allow_reuse_address = (
        True,
        64,
        True,
    )  # measured: with a longer queue the owner stands behind hundreds of strangers (median 1.7 to 2.8 s, not .1 to .3)

    def __init__(self, papers, D):
        self.papers, self.doors, self.room, self.making, self.streams, self.lock = (
            papers,
            D,
            threading.BoundedSemaphore(256),
            threading.BoundedSemaphore(2),
            {},
            threading.Lock(),
        )
        super().__init__(("127.0.0.1", PORT), H)

    def process_request(self, r, a):
        if not self.room.acquire(blocking=False):
            self.shutdown_request(r)
            return
        super().process_request(r, a)

    def process_request_thread(self, r, a):
        try:
            super().process_request_thread(r, a)
        finally:
            self.room.release()

    def handle_error(self, r, a):
        pass  # a caller that hung up


class H(BaseHTTPRequestHandler):
    server_version, sys_version, protocol_version, timeout, disable_nagle_algorithm = (
        "app",
        "",
        "HTTP/1.1",
        120,
        True,
    )  # longer than the tunnel keeps a quiet line (90 s), so it never writes into one we just closed

    def version_string(self):
        return "app"

    def log_message(self, *a):
        pass

    # ---- answers
    def send(self, body=b"", kind="application/json", code=200, cache=PRIVATE, extra=()):
        b = (
            body
            if isinstance(body, bytes)
            else (body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)).encode()
        )
        head = list(extra)
        text = kind.startswith("text/") or "json" in kind or "svg" in kind
        if text and len(b) > 1000 and "gzip" in (self.headers.get("Accept-Encoding") or ""):
            b = gzip.compress(b, 5)
            head += [("Content-Encoding", "gzip")]
        if text:
            head += [("Vary", "Accept-Encoding")]
        self.start(code, kind + ("; charset=utf-8" if text else ""), cache, [*head, ("Content-Length", str(len(b)))])
        if self.command == "HEAD":
            b = b""
        self._headers_buffer.append(b"\r\n" + b)
        self.flush_headers()

    def start(self, code, kind, cache, head):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", cache)
        for k, v in [*GUARD.items(), *head]:
            self.send_header(k, v)
        if self.public():
            self.send_header("Strict-Transport-Security", "max-age=31536000")
        if self.close_connection:
            self.send_header("Connection", "close")

    def no(self, words, code, **more):
        self.send(dict(error=words, **more), code=code)

    def send_error(self, code, message=None, explain=None):
        self.close_connection = True
        if not hasattr(self, "headers") or self.headers is None:
            self.headers = {}
        self.no("This request was not understood.", code)

    # ---- who is asking
    def public(self):
        return (self.headers.get("Host") or "").lower() == PUBLIC

    def caller(self):
        a = self.headers.get(
            "CF-Connecting-IP"
        )  # only this computer can connect here at all, so this was written by the tunnel
        return doors.network(a) if a else "unknown" if self.public() else "here"

    def cookie(self):
        return "__Host-paper-key" if self.public() else "paper-key"

    def known(self):
        """The device, or None. Wrong keys are counted, for each address and in all; a right one always opens."""
        got = [
            v.strip().strip('"')
            for k, _, v in (x.partition("=") for x in (self.headers.get("Cookie") or "").split(";")[:80])
            if k.strip() == self.cookie()
        ][:4]  # by its exact name: another page's cookie, however odd, hides nothing
        if not any(got):
            return None
        who = next(filter(None, (self.server.doors.who(v, self.caller()) for v in got)), None)
        if who is None and self.server.doors.bad.full(self.caller()):
            raise No("Too many tries. Wait ten minutes.", 429)
        return who

    def guard(self):
        """Whether this request may be looked at at all: for our name, and a change only from our own page."""
        h = self.headers
        one = lambda k: len(h.get_all(k) or []) <= 1
        host = (h.get("Host") or "").lower()
        words, code = "", 403
        if not self.path.startswith("/") or not all(map(one, ("Host", "Content-Length", "Origin", "CF-Connecting-IP"))):
            words, code = "This request was not understood.", 400
        elif host != PUBLIC and host not in LOCAL:
            words = "This address is not ours."
        elif h.get("Transfer-Encoding") and not self.empty():
            words, code = "The size of the file is missing.", 411
        elif self.command not in ("GET", "HEAD") and h.get("Origin") not in (
            [f"https://{PUBLIC}"] if host == PUBLIC else [f"http://{x}" for x in LOCAL if x == host]
        ):
            words = "This must come from the app's own page."
        elif self.path.startswith("/api/") and h.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
            words = "This must come from the app's own page."
        elif host == PUBLIC and (h.get("X-Forwarded-Proto") == "http" or '"http"' in (h.get("CF-Visitor") or "")):
            if self.command == "GET":
                self.send(b"", "text/plain", 308, extra=[("Location", f"https://{PUBLIC}{self.path}")])
                return False
            words = "Open the app with https."
        if words:
            self.close_connection = True
            self.no(words, code)
        return not words

    def empty(self):
        """The tunnel passes a request without a body on as "chunked", always for an empty POST, now and then for others (seen 2026-12-28). That much is let through:
        an end mark and nothing before it. The line is closed after the answer, so nothing that follows can be taken for a second request."""
        h = self.headers
        self.close_connection = True
        if h.get_all("Transfer-Encoding") != ["chunked"] or h.get("Content-Length") is not None:
            return False
        try:
            self.connection.settimeout(0.5)
            return self.rfile.readline(8) == b"0\r\n" and self.rfile.readline(8) == b"\r\n"
        except OSError:
            return self.command in ("GET", "HEAD", "DELETE")  # the mark is late, and these need no body
        finally:
            self.connection.settimeout(self.timeout)

    # ---- the way in for every request
    def handle_any(self):
        n = self.headers.get("Content-Length", "0")
        plain = bool(re.fullmatch(r"[0-9]{1,15}", n)) and self.clear()
        self.body = Body(self.rfile, int(n) if plain else 0)
        self.device = None
        self.out = False
        if not plain:
            self.close_connection = True
            return self.no(
                "This request was not understood.", 400
            )  # where it ends is not certain, so nothing after it is read
        try:
            if not self.guard():
                return
            try:
                u = urlsplit(self.path)
                p = [unquote(x) for x in u.path.split("/") if x]
                q = {k: v[0] for k, v in parse_qs(u.query, keep_blank_values=True, max_num_fields=20).items()}
            except ValueError:
                raise No("This address was not understood.")
            if p[:1] == ["api"]:
                self.api(p[1:], q)
            elif self.command in ("GET", "HEAD"):
                self.static(u.path)
            else:
                self.no("There is nothing here.", 404)
        except No as e:
            self.rest()
            self.no(str(e), e.code)
        except (ConnectionError, TimeoutError, socket.timeout):
            self.close_connection = True
        except FileNotFoundError as e:  # deleted while it was being fetched
            if self.out:
                self.close_connection = True
            elif len(p) > 2 and p[1] == "papers" and p[2] not in self.server.papers.all:
                self.no("This paper is not here any more.", 404)
            else:
                log("a request failed:", limits.where(e))
                self.no("This did not work. Try again.", 500)
        except Exception as e:
            log("a request failed:", limits.where(e))
            self.close_connection = True
            if not self.out:
                self.no("This did not work. Try again.", 500)
        finally:
            self.rest()

    do_GET = do_HEAD = do_POST = do_DELETE = handle_any

    def rest(self):
        """What is left of a refused file is taken and thrown away, so that the answer arrives. For a stranger the line is just cut."""
        if not self.body.left:
            return
        if self.device is None or self.body.left > FILE + (
            8 << 20
        ):  # nobody waits for a stranger: a body that never comes would hold one of our lines
            self.close_connection = True
            self.body.left = 0
            try:
                self.connection.settimeout(0.2)
                self.rfile.read1(1 << 16)  # what is there already, so that the answer is not lost
            except (OSError, ValueError):
                pass
            return
        try:
            while self.body.left and self.body.read(1 << 18):
                pass
        except OSError:
            self.close_connection = True
        self.body.left = 0

    def clear(self):
        """Whether every line of the head is `name: value` on a line of its own; the parser takes others too, a proxy may read them another way."""
        return not self.headers.defects and all(
            re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", k) and "\n" not in v and "\r" not in v
            for k, v in self.headers.items()
        )

    def given(self):
        """The JSON sent along."""
        if self.body.left > 1 << 16:
            raise No("This text is too long.", 413)
        try:
            v = json.loads(self.body.read(1 << 16) or b"{}")
        except (ValueError, RecursionError):
            v = None
        if not isinstance(v, dict):
            raise No("This request was not understood.")
        return v

    def static(self, path):
        """The page's own files: only what lies in its folder, only kinds on the list. Anyone may see them; they hold no paper."""
        if path == "/robots.txt":
            return self.send("User-agent: *\nDisallow: /\n", "text/plain")
        name = unquote(path).lstrip("/") or "index.html"
        if "." not in name.rsplit("/", 1)[-1]:
            name = "index.html"  # an address inside the app
        if "\0" in name or len(name) > 200:
            return self.no("There is nothing here.", 404)
        base = PAGE.resolve()
        f = (base / name).resolve()
        kind = STATIC.get(f.suffix[1:].lower())
        if (
            not kind
            or base not in f.parents
            or any(x.startswith(".") for x in f.relative_to(base).parts)
            or not f.is_file()
        ):
            return self.no("There is nothing here.", 404)
        s = f.stat()
        tag = f'"{s.st_mtime_ns:x}-{s.st_size:x}"'
        cache = "private, max-age=604800" if f.suffix in (".woff2", ".ttf") else "private, no-cache, no-transform"
        if self.headers.get("If-None-Match") == tag:
            self.start(304, kind, cache, [("ETag", tag)])
            self.end_headers()
            return
        self.send(f.read_bytes(), kind, cache=cache, extra=[("ETag", tag)])

    # ---- the app
    def api(self, p, q):
        P, D = self.server.papers, self.server.doors
        m = "GET" if self.command == "HEAD" else self.command
        a = p + [None] * 6
        if p == ["pair"] and m == "POST":
            got = D.ask(
                self.headers.get("User-Agent"),
                self.caller(),
                re.sub(r"[^A-Z]", "", self.headers.get("CF-IPCountry") or "")[:2],
            )
            if not got:
                raise No("Too many tries. Wait ten minutes.", 429)
            return self.send(dict(code=got[0], wait=got[1], minutes=doors.CODE_LIFE // 60))
        if p == ["visit"] and m == "POST" and OPEN:
            if self.known():
                return self.send(dict(ok=True))  # the owner, or a visitor who has a space already
            key = D.visit(self.headers.get("User-Agent"), self.caller())
            if not key:
                raise No("Too many tries. Wait ten minutes.", 429)
            return self.send(dict(ok=True), extra=[self.bring(key)])
        if a[0] == "pair" and len(p) == 2 and m == "GET":
            if D.looks.full(self.caller()):
                raise No("Too many tries. Wait ten minutes.", 429)
            key = D.collect(p[1], self.caller())
            if key is False:
                if D.bad.full(self.caller()):
                    raise No("Too many tries. Wait ten minutes.", 429)
                raise No("This code is no longer good. Ask for a new one.", 410)
            return self.send(
                dict(ok=bool(key)),
                extra=[self.bring(key)] if key else [],
            )
        self.device = self.known()
        if self.device is None:
            return self.no("This device is not let in yet.", 401, name=NAME, open=OPEN)
        who = self.device["id"] if self.device["visitor"] else ""  # whose papers these are
        if p == ["me"] and m == "GET":
            return self.send(
                dict(
                    device=self.device["name"],
                    name=NAME,
                    reader=P.reader,
                    visitor=bool(who),
                    limits=dict(
                        file=VISIT_FILE if who else FILE,
                        pages=VISIT_PAGES if who else 0,
                        hours=VISIT_LIFE // 3600 if who else 0,
                        kinds=["pdf", "jpg", "png", "tif", "webp", "heic", "gif", "bmp"],
                    ),
                )
            )
        if p == ["events"] and m == "GET":
            return self.events(P, who)
        if p == ["papers"]:
            if m == "GET":
                return self.send(dict(papers=P.list(who)))
            if m == "POST":
                return self.send(dict(id=P.add(q.get("name", ""), self.body, self.body.left, who)))
        if a[0] == "samples":
            return self.samples(P, p, m, who)
        if a[0] == "papers" and len(p) >= 2:
            j = P.get(p[1], who)  # everything below is for this paper, so this is the one place that decides
            i = j["id"]
            if len(p) == 2 and m == "GET":
                return self.send(P.pages(i))
            if len(p) == 2 and m == "DELETE":
                P.delete(i)
                return self.send(dict(ok=True))
            if len(p) == 3 and a[2] == "name" and m == "POST":
                v = self.given().get("name")
                if not isinstance(v, str) or not v.strip():
                    raise No("Give it a name.")
                P.rename(i, v)
                return self.send(dict(ok=True, name=j["name"]))
            if len(p) == 4 and a[2] == "pages" and m == "GET":
                return self.send(P.page(i, p[3]))
            if len(p) == 5 and a[2] == "pages" and a[4] == "fix" and m in ("POST", "DELETE"):
                return self.send(dict(ok=True, page=self.fix(P, i, p[3], m)))
            if len(p) == 4 and a[2] in ("picture", "original") and m == "GET":
                w = q.get("w", "0")
                f = P.picture(
                    i, p[3], a[2] == "original", min(int(w), 99999) if w.isascii() and w.isdigit() and len(w) < 9 else 0
                )
                return self.send(f.read_bytes(), "image/jpeg")
            if len(p) == 3 and a[2] == "export" and m == "GET":
                return self.export(P, j, q)
        raise No("There is nothing here.", 404)

    def bring(self, key):
        return (
            "Set-Cookie",
            f"{self.cookie()}={key}; Path=/; Max-Age=34560000; Secure; HttpOnly; SameSite=Strict",
        )

    def samples(self, P, p, m, who):
        S = samples()
        if len(p) == 1 and m == "GET":
            return self.send(dict(samples=[{k: s[k] for k in ("id", "title", "note")} for s in S.values()]))
        if len(p) == 2 and p[1] in S and m == "POST":
            return self.send(dict(id=P.sample(p[1], who)))
        if len(p) == 3 and p[1] in S and p[2] == "picture" and m == "GET":
            return self.send((SAMPLES / p[1] / "small.jpg").read_bytes(), "image/jpeg", cache="private, max-age=86400")
        raise No("There is nothing here.", 404)

    def fix(self, P, i, n, m):
        v = self.given()
        whole = lambda x: isinstance(x, int) and not isinstance(x, bool)
        b, r, w, t, kind = (v.get(k) for k in ("block", "run", "word", "text", "as"))
        if m == "POST" and "wrong" in v:
            bad = not whole(b) or not (r is None or whole(r)) or not (w is None or whole(w) and r is not None)
            if bad or not isinstance(v["wrong"], bool) or t is not None or kind is not None:
                raise No("This request was not understood.")
            return P.fix(i, n, lambda f, page: say.mark(f, page, b, r, w, v["wrong"]))
        if not whole(b) or not whole(r) or not (w is None or whole(w)):
            raise No("This request was not understood.")
        if m == "DELETE":
            return P.fix(i, n, lambda f, page: say.undo(f, b, r, w))
        if kind is not None:
            if kind not in say.KINDS or w is not None:
                raise No("This request was not understood.")
            return P.fix(i, n, lambda f, page: say.keep(f, page, b, r, None, "", kind))
        if not isinstance(t, str) or len(t) > 2000:
            raise No("This text is too long." if isinstance(t, str) else "This request was not understood.")
        t = "".join(c if c.isprintable() else " " for c in t)
        return P.fix(i, n, lambda f, page: say.keep(f, page, b, r, w, t))

    def export(self, P, j, q):
        k = q.get("as")
        if k not in KINDS:
            raise No("There is no such download.", 404)
        if not j["pages"]:
            raise No(j["error"] or "Nothing is read yet.", 409)
        d = P.dir / j["id"]
        out = d / f"out-{secrets.token_hex(4)}"
        if not self.server.making.acquire(timeout=60):
            raise No("Other downloads are being made. Try again in a minute.", 503)
        try:
            h = Helper("make.py", d, k, "0" if q.get("marks") == "0" else "1", out)
            try:
                a = h.take(90)
            except Gone as e:
                log("the helper that makes downloads", e)
                raise No("This download could not be made.", 500)
            finally:
                h.end()
            P.get(j["id"])  # deleted while it was made: then that is said
            if a.get("log"):
                log("a download:", a["log"])
            if not a.get("ok"):
                raise No(a.get("refused") or "This download could not be made.", 409 if a.get("refused") else 500)
            name = re.sub(r"\.(pdf|jpe?g|png|tiff?|webp|heic|heif|gif|bmp)$", "", j["name"], flags=re.I) or "Paper"
            b = out.read_bytes()
            out.unlink()
            self.send(
                b,
                KINDS[k],
                extra=[
                    (
                        "Content-Disposition",
                        f"attachment; filename=\"paper.{k}\"; filename*=UTF-8''{quote(f'{name}.{k}', safe='')}",
                    )
                ],
            )
        finally:
            self.server.making.release()
            out.unlink(missing_ok=True)

    def events(self, P, who):
        """A line stays open; the state of a paper is sent when it changes. A device has at most six; a seventh ends the oldest."""
        me, S = queue.Queue(500), self.server
        with S.lock:
            L = S.streams.setdefault(self.device["id"], [])
            L.append(me)
            old = L.pop(0) if len(L) > 6 else None
        if old:
            try:
                old.put_nowait(None)
            except queue.Full:
                pass
        with P.lock:
            P.ears[me] = who
        self.close_connection = True
        self.out = True
        try:
            self.start(200, "text/event-stream; charset=utf-8", PRIVATE, [("X-Accel-Buffering", "no")])
            self.end_headers()
            self.wfile.write(b"retry: 3000\n\n")
            if self.command == "HEAD":
                return
            while True:
                try:
                    m = me.get(timeout=15)
                except queue.Empty:
                    m = ""
                if m is None or not S.doors.still(self.device["id"]):
                    return
                self.wfile.write(
                    b": still here\n\n" if m == "" else b"data: " + json.dumps(m, ensure_ascii=False).encode() + b"\n\n"
                )
        finally:
            with P.lock:
                P.ears.pop(me, None)
            with S.lock:
                if me in L:
                    L.remove(me)
                if not L:
                    S.streams.pop(self.device["id"], None)
