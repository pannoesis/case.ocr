"""The papers: a folder each, holding the file, its pictures, what was read and what was corrected. Deleting one deletes the folder.

  file         as handed in          given-N.jpg   page N as handed in      page-N.json   page N as read
  paper.json   its name and state    seen-N.jpg    page N as the reader saw it   fix-N.json    the corrections on page N

Everything is written beside and moved into place, so a stop at any moment leaves whole files; at the next start the work goes on
with the first page that is not there.

A paper has a holder: "" for the devices the owner let in, which share theirs, or the one visitor who brought it. Nobody else finds it.
"""

import json
import os
import queue
import re
import secrets
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

import say
from config import (
    APP,
    FILE,
    FREE,
    KEEP,
    LOAD_TIME,
    LOG,
    LOOK_TIME,
    PAGE_TIME,
    PAPERS,
    READER,
    SAMPLES,
    VISIT_ALL,
    VISIT_FILE,
    VISIT_LIFE,
    VISIT_PAGES,
    VISIT_PAPERS,
    VISIT_WAITING,
    WAITING,
)
from helper import Gone, Helper

OURS = re.compile(r"\d{8}-\d{6}-[0-9a-f]{8}")
SIZES = (240, 480, 800, 1200, 1600, 2200)  # widths a picture is handed out in; a wish is rounded up


class No(Exception):
    """A wish that is refused; the words are for the person."""

    def __init__(self, words, code=400):
        super().__init__(words)
        self.code = code


writing = threading.Lock()


def log(*a):
    """One line for the owner. The file is turned over when it is large, also while the app runs for months."""
    with writing:
        print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)
        try:
            f = KEEP / "log"
            if f.stat().st_size > LOG and os.path.samestat(f.stat(), os.fstat(1)):
                os.replace(f, KEEP / "log.old")
                n = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                os.dup2(n, 1)
                os.dup2(n, 2)
                os.close(n)
        except OSError:
            pass


def put(path, v):
    t = Path(f"{path}.{secrets.token_hex(3)}.new")
    try:
        with open(t, "wb") as f:
            f.write(json.dumps(v, ensure_ascii=False).encode())
            f.flush()
            os.fsync(f.fileno())
        os.replace(t, path)
    finally:
        t.unlink(missing_ok=True)


def named(name):
    return (
        re.sub(r"[\ud800-\udfff\x00-\x1f\x7f/\\\u200e\u200f\u202a-\u202e\u2066-\u2069]", " ", name).strip()[:180]
        or "Paper"
    )


class Papers:
    def __init__(self):
        self.lock = threading.RLock()
        self.work = threading.Condition(self.lock)
        self.all, self.ears, self.now = {}, {}, None  # ears: a queue for each open line, and whose it is
        self.coming = {}
        self.drawing = threading.Semaphore(2)
        self.reader = dict(name="", id="")
        self.dir = KEEP / "papers"
        self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(KEEP, 0o700)
        self.new = queue.Queue()
        self.eye = None
        for d in sorted(self.dir.iterdir()):
            j = None
            if OURS.fullmatch(d.name) and (d / "file").is_file():
                try:
                    j = json.loads((d / "paper.json").read_text())
                    assert j["id"] == d.name and isinstance(j["pages"], dict)
                except (OSError, ValueError, KeyError, TypeError, AssertionError):
                    j = self.fresh(d.name, "Paper")  # its state was lost, the paper was not
            if j is None:
                shutil.rmtree(d, ignore_errors=True)
                continue  # it never arrived whole, or was being deleted
            for f in [*d.glob("*.new"), *d.glob("out-*")]:
                f.unlink(missing_ok=True)
            j["pages"] = {n: s for n, s in j["pages"].items() if (d / f"page-{n}.json").is_file()}
            self.all[d.name] = j
            if not j["looked"] and not j["error"]:
                self.new.put(d.name)
        for f in (self.looking, self.reading, self.clearing):
            threading.Thread(target=f, daemon=True).start()

    @staticmethod
    def fresh(i, name, holder=""):
        return dict(
            id=i,
            holder=holder,
            name=named(name),
            added=datetime.now().astimezone().isoformat(timespec="seconds"),
            kind="",
            count=0,
            points=None,
            looked=False,
            error="",
            pages={},
            deaths={},
        )

    # ---- what the page is told
    def entry(self, j):
        P = j["pages"].values()
        done = len(P)
        left = not j["error"] and (not j["looked"] or done < j["count"])
        add = lambda k: sum(p.get(k, 0) for p in P)
        stage = (
            "failed"
            if j["error"]
            else "read"
            if not left
            else "opening"
            if not j["looked"] and not j["count"]
            else "reading"
            if self.now and self.now[0] == j["id"]
            else "waiting"
        )
        return dict(
            id=j["id"],
            name=j["name"],
            added=j["added"],
            count=j["count"],
            done=done,
            error=j["error"],
            busy=left,
            kind=j["kind"],
            unsure=add("unsure"),
            unread=add("unread"),
            words=add("words"),
            fixed=add("fixed"),
            wrong=add("wrong"),
            failed=sum(p["status"] == "failed" for p in P),
            stage=stage,
            now=self.now[1] if stage == "reading" else 0,
        )

    def pages(self, i):
        """The entry, and what each page that is read has to be checked: for the leaves of a long paper."""
        with self.lock:
            j = self.get(i)
            return dict(
                self.entry(j),
                pages={
                    n: {k: p.get(k, 0) for k in ("status", "unsure", "unread", "fixed", "wrong")}
                    for n, p in j["pages"].items()
                },
            )

    def held(self, holder):
        return [j for j in self.all.values() if j.get("holder", "") == holder]

    def list(self, holder=""):
        with self.lock:
            return [self.entry(j) for j in sorted(self.held(holder), key=lambda j: j["id"], reverse=True)]

    def get(self, i, holder=None):
        """The paper. With a holder: only if it is theirs, and the answer is the same as for a paper that never was."""
        j = self.all.get(i)
        if j is None or holder is not None and j.get("holder", "") != holder:
            raise No("This paper is not here any more.", 404)
        return j

    def tell(self, i, holder=""):
        """To the lines of the paper's holder; `holder` names them when the paper is gone."""
        with self.lock:
            j = self.all.get(i)
            m = self.entry(j) if j else dict(id=i, gone=True)
            holder = j.get("holder", "") if j else holder
            for q in [q for q, h in self.ears.items() if h == holder]:
                try:
                    q.put_nowait(m)
                except queue.Full:
                    pass  # it is far behind; it asks for the list when it wakes

    def save(self, j):
        with self.lock:
            if j["id"] in self.all:
                put(self.dir / j["id"] / "paper.json", j)
        self.tell(j["id"])

    # ---- in and out
    def add(self, name, src, size, holder=""):
        if not size:
            raise No("This file is empty.")
        most = VISIT_FILE if holder else FILE
        if size > most:
            raise No(f"This file is larger than {most >> 20} MB.", 413)
        i = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(4)
        d = self.dir / i
        with self.lock:
            if holder:
                self.room(holder)
                if sum(self.entry(j)["busy"] for j in self.held(holder)) >= VISIT_WAITING:
                    raise No("Your other papers are still being read. Try again in a minute.", 429)
            if sum(self.entry(j)["busy"] for j in self.all.values()) + len(self.coming) >= WAITING:
                raise No("Many papers are waiting already. Try again when some are read.", 429)
            if len(self.all) >= PAPERS:
                raise No("There is no room for more papers. Delete some first.", 507)
            if shutil.disk_usage(self.dir).free - sum(self.coming.values()) - 3 * size < FREE:
                raise No("The disk is nearly full. Delete some papers first.", 507)
            self.coming[i] = size
        try:
            d.mkdir(mode=0o700)
            j = self.fresh(i, name, holder)
            left = size
            with open(d / "file.new", "wb") as o:
                while left:
                    b = src.read(min(left, 1 << 18))
                    if not b:
                        raise No("The file did not arrive whole.")
                    o.write(b)
                    left -= len(b)
                o.flush()
                os.fsync(o.fileno())
            put(d / "paper.json", j)
            os.replace(d / "file.new", d / "file")  # its name first: a whole file without one never lies there
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        finally:
            with self.lock:
                self.coming.pop(i, None)
        with self.lock:
            self.all[i] = j
            self.new.put(i)
        self.tell(i)
        return i

    def room(self, holder):
        """Refuses when a visitor, or all of them together, have as many papers as there is room for."""
        if len(self.held(holder)) >= VISIT_PAPERS:
            raise No(f"You have {VISIT_PAPERS} papers here. Delete one to add another.", 429)
        if sum(bool(j.get("holder")) for j in self.all.values()) >= VISIT_ALL:
            raise No("Many people are trying this at the moment. Try again later.", 429)

    def sample(self, name, holder=""):
        """A paper that was read before, put among the holder's own: opened, corrected and downloaded like any other. The same one is not added twice."""
        s = samples().get(name)
        if s is None:
            raise No("There is no such sample.", 404)
        with self.lock:
            for j in self.held(holder):
                if j.get("sample") == name:
                    return j["id"]
            if holder:
                self.room(holder)
            i = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(4)
            d = self.dir / i
            d.mkdir(mode=0o700)
            try:
                for f, g in (
                    ("file", "file"),
                    ("file", "given-1.jpg"),
                    ("seen-1.jpg", "seen-1.jpg"),
                    ("page-1.json", "page-1.json"),
                ):
                    shutil.copyfile(SAMPLES / name / f, d / g)
                j = self.fresh(i, s["title"], holder) | dict(
                    sample=name, kind="picture", count=1, looked=True, pages={"1": s["page"]}
                )
                put(d / "paper.json", j)
            except BaseException:
                shutil.rmtree(d, ignore_errors=True)
                raise
            self.all[i] = j
        self.tell(i)
        return i

    def clearing(self):
        """Visitors' papers go after a day, whether or not the visitor comes back."""
        while True:
            for i, j in list(self.all.items()):
                if j.get("holder") and time.time() - datetime.fromisoformat(j["added"]).timestamp() > VISIT_LIFE:
                    try:
                        self.delete(i)
                    except (No, OSError) as e:
                        log("a visitor's paper could not be cleared:", type(e).__name__)
            time.sleep(min(600, VISIT_LIFE / 4))

    def delete(self, i):
        with self.lock:
            holder = self.get(i).get("holder", "")
            d, g = self.dir / i, self.dir / f"gone-{i}"
            os.replace(d, g)
            self.all.pop(i)  # moved first: a helper still at work on it finds nothing to write into
        shutil.rmtree(g, ignore_errors=True)
        self.tell(i, holder)
        if g.exists():
            shutil.rmtree(g, ignore_errors=True)
        if g.exists():
            raise No("Some of its files could not be deleted. They go when the app starts again.", 500)

    def rename(self, i, name):
        with self.lock:
            j = self.get(i)
            j = {**j, "name": named(name)}
            put(self.dir / i / "paper.json", j)
            self.all[i]["name"] = j["name"]  # kept first, shown after
        self.tell(i)

    # ---- a page
    def number(self, i, n):
        j = self.get(i)
        if not n.isascii() or not n.isdigit() or len(n) > 4 or not int(n) or j["count"] and int(n) > j["count"]:
            raise No("This paper has no such page.", 404)
        return j, int(n)

    def read(self, i, n):
        try:
            return json.loads((self.dir / i / f"page-{n}.json").read_text())
        except FileNotFoundError:
            return None

    def fixes(self, i, n):
        try:
            return json.loads((self.dir / i / f"fix-{n}.json").read_text())
        except (FileNotFoundError, ValueError):
            return {}

    def page(self, i, n):
        with self.lock:
            j, n = self.number(i, n)
            p = self.read(i, n) if str(n) in j["pages"] else None
            if p is None:
                if j["error"]:
                    raise No(j["error"], 409)
                return dict(wait=True, reading=self.now == (i, n))
            return say.fixed(p, self.fixes(i, n))

    def fix(self, i, n, change):
        with self.lock:
            j, n = self.number(i, n)
            p = self.read(i, n)
            if p is None:
                raise No("This page is not read yet.", 409)
            try:
                f = change(self.fixes(i, n), p)
            except (ValueError, KeyError, IndexError):
                raise No("There is no such word on this page.", 404)
            put(self.dir / i / f"fix-{n}.json", f)
            p = say.fixed(p, f)
            s = j["pages"].get(str(n))
            if s is not None:
                s.update({k: p[k] for k in ("words", "unsure", "unread", "fixed", "wrong")})
            self.save(j)
            return p

    def picture(self, i, n, given, width):
        """The file of a page's picture, about as wide as asked."""
        j, n = self.number(i, n)
        d = self.dir / i
        f = d / f"{'given' if given else 'seen'}-{n}.jpg"
        if not given and not f.is_file() and str(n) in j["pages"]:
            f = d / f"given-{n}.jpg"  # a page that could not be read is shown as it came
        if not f.is_file():
            raise No("This picture is not ready yet.", 404)
        w = next((s for s in SIZES if s >= width), 0) if width else 0
        if not w:
            return f
        s = f.with_name(f"{f.stem}-w{w}.jpg")
        if s.is_file():
            return s
        from PIL import Image

        with self.drawing:
            im = Image.open(f)
            if im.size[0] <= w:
                return f
            h = max(1, round(im.size[1] * w / im.size[0]))
            im.draft("RGB", (w, h))
            im = im.convert("RGB").resize((w, h), Image.Resampling.LANCZOS, reducing_gap=2)
            t = s.with_name(f"{s.stem}.{secrets.token_hex(3)}.new")
            try:
                im.save(t, "JPEG", quality=82, progressive=True)
                os.replace(t, s)
            finally:
                t.unlink(missing_ok=True)
        return s

    # ---- opening new files, one after the other
    def looking(self):
        while True:
            i = self.new.get()
            j = self.all.get(i)
            if j is None:
                continue
            try:
                self.look(i, j)
            except Exception as e:
                import limits

                log("opening a file failed:", limits.where(e))
                with self.lock:
                    if i in self.all:
                        j["error"] = j["error"] or "This file could not be opened."
                        self.quietly(j)

    def quietly(self, j):
        try:
            self.save(j)
        except OSError as e:
            log("could not write a paper's state:", type(e).__name__)

    def look(self, i, j):
        few = dict(OCR_PAGES=str(VISIT_PAGES)) if j.get("holder") else None
        h = Helper("look.py", which()[0], self.dir / i, env=few)
        try:
            while True:
                try:
                    a = h.take(LOOK_TIME)
                except Gone as e:
                    log("the helper that opens files", e)
                    a = (
                        dict(done=True)
                        if j["count"] and j["kind"] == "pdf"
                        else dict(refused="This file could not be opened.")
                    )  # the reader may still manage a PDF whose picture we could not draw
                with self.lock:
                    if i not in self.all:
                        return
                    if "log" in a:
                        log("opening a file:", a["log"])
                    if "count" in a:
                        j.update(count=a["count"], kind=a["kind"], points=a.get("points"))
                        self.save(j)
                        if a["kind"] == "pdf":
                            self.work.notify_all()
                    if "given" in a:
                        self.tell(i)
                    if "refused" in a:
                        j["error"] = a["refused"]
                    if "refused" in a or "done" in a:
                        j["looked"] = True
                        self.save(j)
                        self.work.notify_all()
                        return
        finally:
            h.end()

    # ---- reading, one page at a time
    def next(self):
        """The owner's papers before visitors', then the paper with the fewest pages read, so a photo does not wait for a long PDF."""
        c = [
            j
            for j in self.all.values()
            if not j["error"] and j["count"] and (j["looked"] or j["kind"] == "pdf") and len(j["pages"]) < j["count"]
        ]
        if not c:
            return None
        j = min(c, key=lambda j: (bool(j.get("holder")), len(j["pages"]), j["id"]))
        return j["id"], next(n for n in range(1, j["count"] + 1) if str(n) not in j["pages"])

    def reading(self):
        good, wait = None, 5
        while True:
            try:
                want = which()
                if self.eye and self.eye.conf != want:
                    log("another reader is asked for")
                    self.eye.end()
                    self.eye = None
                if self.eye is None:
                    try:
                        self.eye = self.open(want)
                        good, wait = want, 5
                    except Gone as e:
                        log("the reader did not start:", e)
                        if good and good != want:
                            log("going on with the one before")
                            self.eye = self.open(good)
                            self.eye.conf = want
                        else:
                            time.sleep(wait)
                            wait = min(300, wait * 2)
                            continue
                with self.lock:
                    while not (t := self.next()):
                        self.work.wait(5)
                        if which() != self.eye.conf:
                            break
                    if not t:
                        continue
                    self.now = t
                    self.tell(t[0])
                try:
                    self.one(*t)
                finally:
                    with self.lock:
                        self.now = None
                    self.tell(t[0])
            except Gone as e:
                log("the reader", e)
                if self.eye:
                    self.eye.end()
                    self.eye = None
            except Exception as e:  # a full disk, a file taken away: say so and go on
                import limits

                log("reading:", limits.where(e))
                time.sleep(5)

    def open(self, conf):
        h = Helper("read.py", *conf)
        a = h.take(LOAD_TIME)
        if not a.get("ready"):
            h.end()
            raise Gone(a.get("broken") or "it said nothing")
        h.conf = conf
        self.reader = dict(name=a["name"], id=a["id"])
        log(f"reader {a['name']} {a['id']} loaded in {a['seconds']} s, {a['memory'][0]} MB")
        return h

    def one(self, i, n):
        j = self.all.get(i)
        d = self.dir / i
        if j is None:
            return
        try:
            self.eye.ask(folder=str(d), page=n)
            a = self.eye.take(PAGE_TIME)
        except Gone as e:
            with self.lock:  # once may be bad luck; a page that ends the reader twice is set aside
                k = j["deaths"][str(n)] = j["deaths"].get(str(n), 0) + (2 if str(e) == "too slow" else 1)
                if i in self.all and k >= 2:
                    self.lost(
                        j,
                        n,
                        "This page took too long to read." if str(e) == "too slow" else "This page could not be read.",
                    )
                elif i in self.all:
                    self.quietly(j)
            raise
        if a.get("log"):
            log("a page:", a["log"])
        if "reader" in a:
            self.reader = a["reader"]
        with self.lock:
            if i not in self.all or a.get("gone"):
                return
            if "refused" in a:
                j["error"] = a["refused"]
            elif "failed" in a:
                self.lost(j, n, a["failed"])
                return
            else:
                j["pages"][str(n)] = a["page"]
                j["count"] = max(j["count"], n)
                log(f"a page read in {a['seconds']} s, {a['memory'][0]} MB, at most {a['memory'][1]} MB")
            self.save(j)

    def lost(self, j, n, words):
        put(
            self.dir / j["id"] / f"page-{n}.json",
            dict(
                n=n, status="failed", message=words, blocks=[], width=0, height=0, words=0, unsure=0, unread=0, sure=0
            ),
        )
        j["pages"][str(n)] = dict(status="failed", words=0, unsure=0, unread=0)
        self.save(j)


def samples():
    """The papers for a first look: name -> title, what it shows, and the state of its one page."""
    try:
        L = json.loads((SAMPLES / "samples.json").read_text())
    except (FileNotFoundError, ValueError):
        return {}
    return {s["id"]: s for s in L if re.fullmatch(r"[a-z0-9-]{1,40}", s["id"])}


def which():
    """The reader's folder and the folder of its models, from the one line of reader.conf."""
    for l in READER.read_text().splitlines():
        l = l.split("#")[0].split()
        if l:
            return str(APP / l[0]), str(
                (APP if not Path(l[0]).is_absolute() else Path(l[0])) / (l[1] if len(l) > 1 else "models")
            )
    raise Gone("reader.conf names no reader")
