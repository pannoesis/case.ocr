"""What the tests share: a paper folder made from what the real reader said (tests/real), and a run of the app on its own port and folder."""

import atexit, json, os, shutil, signal, socket, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
APP = HERE.parent
SERVER = APP / "server"
REAL = HERE / "real"
sys.path.insert(0, str(SERVER))
WORK = Path(os.environ.get("OCR_TESTS", tempfile.gettempdir())) / "ocr-tests"


signal.signal(
    signal.SIGTERM, lambda *_: sys.exit(1)
)  # cut off by its time limit, a part still stops the app it started


def folder(name, kind="picture", fixes=None, original=None, points=None):
    """A paper as the app keeps it, from pages the real reader read."""
    WORK.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=WORK))
    import cv2, places, settle

    P = json.load(open(REAL / f"{name}.json"))
    j = dict(
        id="x",
        name=f"{name}.png",
        added="2026-12-28T14:00:00+03:00",
        kind=kind,
        count=len(P),
        points=points,
        looked=True,
        error="",
        pages={},
    )
    for p in P:
        im = settle.settle(p, cv2.imread(str(REAL / f"{name}-{p['n']}.jpg")))
        places.find(p, im)
        json.dump(p, open(d / f"page-{p['n']}.json", "w"), ensure_ascii=False)
        j["pages"][str(p["n"])] = dict(status=p["status"])
        cv2.imwrite(str(d / f"seen-{p['n']}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    for n, f in (fixes or {}).items():
        json.dump(f, open(d / f"fix-{n}.json", "w"), ensure_ascii=False)
    json.dump(j, open(d / "paper.json", "w"), ensure_ascii=False)
    if original:
        shutil.copy(original, d / "file")
    return d


def make(d, kind, marks=True):
    """The download, made as the app makes it: in a helper with its limits."""
    out = d / f"out.{kind}"
    r = subprocess.run(
        [sys.executable, "-B", str(SERVER / "make.py"), str(d), kind, "1" if marks else "0", str(out)],
        capture_output=True,
        timeout=55,
    )
    a = json.loads(r.stdout)
    assert a.get("ok"), a
    return out


class Answer:
    def __init__(self, r):
        self.code, self.head, self.raw = r.status, r.headers, r.read()

    @property
    def json(self):
        return json.loads(self.raw)


class App:
    """The app on a port and in a folder of its own, with the stand-in reader (or another)."""

    def __init__(self, name, reader=None, **env):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        WORK.mkdir(parents=True, exist_ok=True)
        self.dir = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=WORK))
        self.keep = self.dir / "keep"
        self.conf = self.dir / "reader.conf"
        self.read_with(reader or f"{HERE}/fake models")
        self.env = {
            **os.environ,
            "OCR_KEEP": str(self.keep),
            "OCR_PORT": str(self.port),
            "OCR_READER": str(self.conf),
            "OCR_PAGE": str(HERE / "page"),
            "OCR_FREE": "1000000000",
            **{k: str(v) for k, v in env.items()},
        }
        self.origin = f"http://127.0.0.1:{self.port}"
        self.key = None
        atexit.register(self.stop)
        self.start()

    def read_with(self, line):
        self.conf.write_text("# reader\n" + line + "\n")

    def script(self, name, *a):
        return subprocess.run([str(APP / "bin" / name), *a], env=self.env, capture_output=True, text=True, timeout=50)

    def start(self):
        r = self.script("start.sh")
        assert r.returncode == 0, r.stdout
        return r.stdout

    def stop(self):
        return self.script("stop.sh").stdout

    def pid(self):
        return int((self.keep / "running").read_text())

    def log(self):
        return (self.keep / "log").read_text()

    def ask(self, m, path, body=None, key="mine", head=None, host=None, origin="ours", timeout=30):
        import http.client

        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        h = dict(Host=host or f"127.0.0.1:{self.port}")
        outside = host == "documents.example.com"
        if m != "GET" and origin:
            h["Origin"] = origin if origin != "ours" else "https://documents.example.com" if outside else self.origin
        k = self.key if key == "mine" else key
        if k:
            h["Cookie"] = ("__Host-paper-key=" if outside else "paper-key=") + k
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        h.update(head or {})
        c.request(m, path, body, {k: v for k, v in h.items() if v is not None})
        a = Answer(c.getresponse())
        c.close()
        return a

    def pair(self, **k):
        """A new device, let in the way the owner does it. Its key."""
        a = self.ask("POST", "/api/pair", key=None, **k)
        assert a.code == 200, a.raw
        a = a.json
        r = self.script("approve.sh", a["code"])
        assert "Let in" in r.stdout, r.stdout
        g = self.ask("GET", f"/api/pair/{a['wait']}", key=None, **k)
        assert g.json == dict(ok=True)
        return g.head["Set-Cookie"].split("=", 1)[1].split(";")[0]

    def put(self, name, data):
        a = self.ask("POST", "/api/papers?name=" + __import__("urllib.parse").parse.quote(name), data)
        assert a.code == 200, a.raw
        return a.json["id"]

    def paper(self, i):
        return next((p for p in self.ask("GET", "/api/papers").json["papers"] if p["id"] == i), None)

    def until(self, i, what=lambda p: not p["busy"], seconds=40):
        t = time.time()
        while time.time() - t < seconds:
            p = self.paper(i)
            if p and what(p):
                return p
            time.sleep(0.1)
        raise AssertionError(("too slow", p, self.log()[-800:]))

    def end(self):
        print(self.stop().strip())
        shutil.rmtree(self.dir, ignore_errors=True)


def png(w=400, h=150, form=".png", text=True):
    import cv2, numpy as np

    im = np.full((h, w, 3), 240, np.uint8)
    if text:
        cv2.putText(im, "abc 123", (20, h // 2), 0, 1, (20, 20, 20), 2)
    return cv2.imencode(form, im)[1].tobytes()


def tests(g):
    """Runs every function named t_... in the order written; says which failed."""
    import traceback

    bad = 0
    t0 = time.time()
    for n, f in [(n, f) for n, f in g.items() if n.startswith("t_")]:
        t = time.time()
        try:
            f()
            print(f"ok    {n[2:].replace('_', ' ')}  {time.time() - t:.1f} s", flush=True)
        except Exception:
            bad += 1
            print(f"FAIL  {n[2:].replace('_', ' ')}\n{traceback.format_exc()}", flush=True)
    print(f"{'all good' if not bad else f'{bad} failed'} in {time.time() - t0:.0f} s")
    return bad
