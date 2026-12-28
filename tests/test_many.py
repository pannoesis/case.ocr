"""Many at once, a file of the largest size, and long papers."""

import threading
from base import *

A = App("many")
A.key = A.pair()
rss = lambda: int(next(l for l in open(f"/proc/{A.pid()}/status") if l.startswith("VmRSS")).split()[1]) // 1024


def t_the_largest_file():
    m = rss()
    t = time.time()
    d = png(700, 500, ".bmp")
    a = A.ask("POST", "/api/papers?name=big.bmp", d + b"\0" * ((95 << 20) - len(d)), timeout=50)
    assert a.code == 200, a.raw
    print(f"      95 MB taken in {time.time() - t:.1f} s; memory {m} MB before, {rss()} after")
    p = A.until(a.json["id"])
    assert not p["error"], p
    A.ask("DELETE", f"/api/papers/{p['id']}")
    a = A.ask("POST", "/api/papers?name=big.bmp", b"\0" * ((95 << 20) + 1), timeout=50)
    assert a.code == 413 and "95 MB" in a.json["error"]


def t_many_callers_at_once():
    i = A.put("x.png", png())
    A.until(i)
    codes, slow = [], []

    def go(k):
        for p in (
            "/api/papers",
            f"/api/papers/{i}/pages/1",
            f"/api/papers/{i}/picture/1?w=300",
            f"/api/papers/{i}/export?as=txt" if k % 8 == 0 else "/api/me",
        ):
            t = time.time()
            codes.append(A.ask("GET", p, timeout=50).code)
            slow.append(time.time() - t)

    T = [threading.Thread(target=go, args=(k,)) for k in range(40)]
    [x.start() for x in T]
    [x.join() for x in T]
    assert codes == [200] * 160, set(codes)
    slow.sort()
    print(f"      160 requests by 40 callers: half in {slow[80] * 1000:.0f} ms, all in {slow[-1] * 1000:.0f} ms")


def t_corrections_from_two_devices_at_once():
    i = A.put("x.png", png())
    A.until(i)
    T = [
        threading.Thread(
            target=A.ask, args=("POST", f"/api/papers/{i}/pages/1/fix", dict(block=b, run=r, word=0, text=f"w{b}{r}"))
        )
        for b, r in ((0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2), (3, 3))
    ]
    [x.start() for x in T]
    [x.join() for x in T]
    assert A.ask("GET", f"/api/papers/{i}/pages/1").json["fixed"] == 10


def t_open_lines_are_bounded():
    S = []
    for _ in range(9):
        s = socket.create_connection(("127.0.0.1", A.port))
        s.settimeout(6)
        s.sendall(f"GET /api/events HTTP/1.1\r\nHost: 127.0.0.1:{A.port}\r\nCookie: paper-key={A.key}\r\n\r\n".encode())
        s.recv(4000)
        S.append(s)
    time.sleep(0.5)
    ended = 0
    for s in S[:3]:
        try:
            while s.recv(4000):
                pass
            ended += 1
        except TimeoutError:
            pass
    assert ended == 3 and A.ask("GET", "/api/me").code == 200
    [s.close() for s in S]


def t_a_long_paper():
    import test_pdf

    n = 200
    i = A.put("long.pdf", test_pdf.blank(*[(300, 300)] * n))
    p = A.until(i, seconds=45)
    assert p["done"] == n
    t = time.time()
    L = {k: len(A.ask("GET", f"/api/papers/{i}/export?as={k}", timeout=50).raw) for k in ("docx", "xlsx", "json")}
    print(f"      {n} pages; docx, xlsx and json in {time.time() - t:.1f} s; memory {rss()} MB", L)


r = tests(globals())
A.end()
sys.exit(r)
