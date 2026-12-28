"""Who may open the app: devices the owner let in on this computer, and nobody else. When the app is open to visitors (OCR_OPEN=1)
anyone gets a key at once, but a visitor's key opens only what that visitor brought.

A new device asks and is shown a code. Only approve.sh, run on this computer, lets it in: it writes to the same small file, there is
no way to do it over the web. The device then gets a long random key, once; only its SHA-256 is kept.
"""

import hashlib
import ipaddress
import re
import secrets
import sqlite3
import threading
import time
from collections import deque

from config import CODE_LIFE, KEEP, UNUSED, VISIT_LIFE

LETTERS = "ABCDEFGHJKMNPQRTUVWXY2346789"  # none that is easily taken for another
SPAN = 600


def hashed(t):
    return hashlib.sha256(t.encode()).hexdigest()


class Often:
    """How often something happened in the last ten minutes, by address and in all."""

    def __init__(self, each, total):
        self.each, self.total, self.at, self.all, self.lock = each, total, {}, deque(), threading.Lock()

    def full(self, who, add=True):
        now = time.monotonic()
        with self.lock:
            if len(self.at) > 5000:
                self.at = {k: v for k, v in self.at.items() if v and v[-1] > now - SPAN}
            q = self.at.setdefault(who, deque())
            for d in (q, self.all):
                while d and d[0] < now - SPAN:
                    d.popleft()
            if len(q) >= self.each or len(self.all) >= self.total and who != "here":
                return True  # a crowd outside never shuts out this computer
            if add:
                q.append(now)
                self.all.append(now)
            return False


def network(a):
    """An address as one caller: with the long addresses, a whole home has billions."""
    try:
        i = ipaddress.ip_address(a.strip())
    except ValueError:
        return "unknown"
    return str(i) if i.version == 4 else str(ipaddress.ip_network((i, 64), strict=False))


def device(agent):
    """A plain name for a device, from what its browser says of itself."""
    a = agent or ""
    has = lambda *w: any(x in a for x in w)
    what = (
        "iPhone"
        if has("iPhone")
        else "iPad"
        if has("iPad")
        else ("Android phone" if has("Mobile") else "Android tablet")
        if has("Android")
        else "Windows computer"
        if has("Windows")
        else "Mac"
        if has("Macintosh")
        else "Linux computer"
        if has("Linux", "X11")
        else "Device"
    )
    with_ = (
        "Edge"
        if has("Edg")
        else "Samsung Internet"
        if has("SamsungBrowser")
        else "Opera"
        if has("OPR/")
        else "Firefox"
        if has("Firefox", "FxiOS")
        else "Chrome"
        if has("Chrome", "CriOS")
        else "Safari"
        if has("Safari")
        else ""
    )
    return f"{what}, {with_}" if with_ else what


class Doors:
    def __init__(self):
        KEEP.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.file = KEEP / "devices.db"
        self.here = threading.local()
        self.asks, self.bad, self.looks = Often(6, 60), Often(20, 300), Often(600, 6000)
        self.visits = Often(60, 1200)  # a whole office may stand behind one address
        self.seen = {}
        d = self.db()
        d.execute(
            "create table if not exists waiting(code text unique, wait text primary key, name text, address text, land text, at real, ok int default 0, device text)"
        )
        d.execute(
            "create table if not exists devices(id text primary key, name text, key text unique, at real, seen real, address text, used int default 0, visitor int default 0)"
        )
        if "visitor" not in [r[1] for r in d.execute("pragma table_info(devices)")]:
            d.execute("alter table devices add column visitor int default 0")

    def db(self):
        d = getattr(self.here, "d", None)
        if d is None:
            d = self.here.d = sqlite3.connect(self.file, timeout=10, isolation_level=None)
            d.execute("pragma secure_delete=on")
            d.row_factory = sqlite3.Row
        return d

    def sweep(self, d):
        now = time.time()
        d.execute("delete from devices where used=0 and at<?", (now - CODE_LIFE,))
        d.execute("delete from devices where used=1 and seen<?", (now - UNUSED,))
        d.execute("delete from waiting where at<?", (now - CODE_LIFE,))
        d.execute("delete from devices where visitor=1 and seen<?", (now - VISIT_LIFE,))

    # ---- a visitor
    def visit(self, agent, address):
        """A key for a space of its own, or None when there were too many."""
        if self.visits.full(address):
            return None
        d = self.db()
        self.sweep(d)
        key, now = secrets.token_urlsafe(32), time.time()
        d.execute(
            "insert into devices(id,name,key,at,seen,address,used,visitor) values(?,?,?,?,?,?,1,1)",
            (secrets.token_hex(8), device(agent), hashed(key), now, now, address),
        )
        return key

    # ---- a new device
    def ask(self, agent, address, land):
        """(code, wait) or None when there were too many."""
        if self.asks.full(address):
            return None
        d = self.db()
        self.sweep(d)
        wait = secrets.token_urlsafe(32)
        for _ in range(20):
            code = "".join(secrets.choice(LETTERS) for _ in range(4))
            if not (any(c.isdigit() for c in code) and any(c.isalpha() for c in code)):
                continue
            try:
                d.execute(
                    "insert into waiting(code,wait,name,address,land,at) values(?,?,?,?,?,?)",
                    (code, hashed(wait), device(agent), address, land, time.time()),
                )
                return code, wait
            except sqlite3.IntegrityError:
                continue
        return None

    def collect(self, wait, address):
        """The key for a device that was let in; None while it waits; False when there is no such request.
        Until the key is first used it can be fetched again, each time a new one: a phone may lose the answer."""
        d = self.db()
        w = d.execute("select * from waiting where wait=? and at>?", (hashed(wait), time.time() - CODE_LIFE)).fetchone()
        if w is None:
            return False
        if not w["ok"]:
            return None
        key = secrets.token_urlsafe(32)
        d.execute("begin immediate")
        try:
            if (
                d.execute("select 1 from devices where id=? and used=1", (w["device"],)).fetchone()
                or not d.execute("select 1 from waiting where wait=? and ok=1", (w["wait"],)).fetchone()
            ):
                d.execute("commit")
                return False  # in already, or shut out this very moment
            d.execute(
                "insert or replace into devices(id,name,key,at,seen,address) values(?,?,?,?,?,?)",
                (w["device"], w["name"], hashed(key), time.time(), time.time(), address),
            )
            d.execute("commit")
        except sqlite3.Error:
            d.execute("rollback")
            raise
        return key

    # ---- a known one
    def who(self, key, address):
        if not key or not re.fullmatch(r"[\w-]{43}", key):
            return None
        now = time.time()
        d = self.db()
        r = d.execute("select * from devices where key=? and seen>?", (hashed(key), now - UNUSED)).fetchone()
        if r is None:
            return None
        if not r["used"]:
            d.execute("update devices set used=1 where id=?", (r["id"],))
            d.execute("delete from waiting where device=?", (r["id"],))
        if now - self.seen.get(r["id"], 0) > 300:
            self.seen[r["id"]] = now
            d.execute("update devices set seen=?, address=? where id=?", (now, address, r["id"]))
        return dict(id=r["id"], name=r["name"], visitor=bool(r["visitor"]))

    def still(self, i):
        return self.db().execute("select 1 from devices where id=?", (i,)).fetchone() is not None

    # ---- on this computer only (approve.sh)
    def approve(self, code):
        d = self.db()
        self.sweep(d)
        d.execute("begin immediate")
        w = d.execute("select * from waiting where code=?", (code.upper().replace("-", "").strip(),)).fetchone()
        if w and not w["ok"]:
            d.execute("update waiting set ok=1, device=? where wait=?", (secrets.token_hex(3), w["wait"]))
        d.execute("commit")
        return w

    def out(self, i):
        return (
            self.db().execute("delete from devices where id=?", (i,)).rowcount
            + self.db().execute("delete from waiting where device=?", (i,)).rowcount
        )

    def out_all(self):
        """Every device, also one that was let in and has not come yet, and every code that waits. How many could have opened the app."""
        d = self.db()
        d.execute("begin immediate")
        n = len({r[0] for r in d.execute("select id from devices union select device from waiting where ok=1")})
        d.execute("delete from devices")
        d.execute("delete from waiting")
        d.execute("commit")
        return n

    def lists(self):
        """(who waits, who is let in and has not come yet, who is in, how many visitors)"""
        d = self.db()
        self.sweep(d)
        return (
            d.execute("select * from waiting where ok=0 order by at").fetchall(),
            d.execute("select * from waiting where ok=1 order by at").fetchall(),
            d.execute("select * from devices where used=1 and visitor=0 order by seen desc").fetchall(),
            d.execute("select count(*) from devices where visitor=1").fetchone()[0],
        )


def main(argv):
    import os

    os.umask(0o077)
    D = Doors()
    ago = lambda t: (
        lambda s: (
            f"{s} seconds ago"
            if s < 90
            else f"{s // 60} minutes ago"
            if s < 5400
            else f"{s // 3600} hours ago"
            if s < 172800
            else f"{s // 86400} days ago"
        )
    )(int(time.time() - t))
    clean = lambda t: "".join(c for c in t or "" if c.isprintable())
    if argv[:1] == ["out"] and len(argv) == 2:
        if argv[1] == "all":
            print(f"{D.out_all()} shut out. Every device needs a new code.")
            return 0
        if D.out(argv[1]):
            print("This device is shut out.")
            return 0
        print("There is no device with this number. bin/approve.sh shows them.")
        return 1
    if len(argv) == 1 and not argv[0].startswith("-"):
        w = D.approve(argv[0])
        if w is None:
            print("No device waits with this code. A code is good for 10 minutes; the device can ask for a new one.")
            return 1
        print(f"Let in: {clean(w['name'])}, {clean(w['address'])}{' ' + clean(w['land']) if w['land'] else ''}.")
        return 0
    if argv:
        print(
            "approve.sh             who waits, and who is in\napprove.sh CODE        let the device in that shows this code\napprove.sh out NUMBER  shut a device out (or: out all)"
        )
        return 1
    W, N, L, V = D.lists()
    print("Waiting:" if W else "Nobody waits.")
    for w in W:
        print(
            f"  {w['code']}   {clean(w['name'])}, {clean(w['address'])}{' ' + clean(w['land']) if w['land'] else ''}, {ago(w['at'])}"
        )
    print("May open the app:" if L or N else "No device may open the app yet.")
    for r in L:
        print(f"  {r['id']}   {clean(r['name'])}, let in {ago(r['at'])}, last seen {ago(r['seen'])}")
    for r in N:
        print(
            f"  {r['device']}   {clean(r['name'])}, {clean(r['address'])}{' ' + clean(r['land']) if r['land'] else ''}, let in, has not come yet"
        )
    if V:
        print(f"Visitors in the last day: {V}. Each sees only their own papers.")
    if W:
        print("To let one in: bin/approve.sh CODE")
    if L or N:
        print("To shut one out: bin/approve.sh out NUMBER")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main(sys.argv[1:]))
