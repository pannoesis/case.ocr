"""Nobody gets in without the owner; other pages, other names and guessing get nowhere."""

from base import *

A = App("doors", OCR_CODE_LIFE=6)
OUT = "documents.example.com"
F = lambda ip, **k: {"CF-Connecting-IP": ip, "CF-IPCountry": "ET", "X-Forwarded-Proto": "https", **k}


def t_nothing_without_a_key():
    for m, p in [
        ("GET", "/api/me"),
        ("GET", "/api/papers"),
        ("POST", "/api/papers?name=x"),
        ("GET", "/api/events"),
        ("GET", "/api/papers/20261228-000000-00000000/pages/1"),
        ("DELETE", "/api/papers/x"),
        ("GET", "/api/approve"),
        ("GET", "/api"),
    ]:
        a = A.ask(m, p, b"xx" if m == "POST" else None)
        assert a.code == 401, (m, p, a.code)
    assert not list((A.keep / "papers").iterdir())


def t_a_code_is_let_in_only_here():
    a = A.ask("POST", "/api/pair", host=OUT, head=F("9.9.9.9", **{"User-Agent": "x\x1b[31m Windows Firefox"})).json
    assert len(a["code"]) == 4
    w = f"/api/pair/{a['wait']}"
    g = A.ask("GET", w, host=OUT, head=F("9.9.9.9"))
    assert g.json == dict(ok=False) and not g.head["Set-Cookie"]
    s = A.script("approve.sh").stdout
    assert a["code"] in s and "Windows computer, Firefox, 9.9.9.9 ET" in s, s
    assert "No device waits" in A.script("approve.sh", "ZZZZ").stdout
    assert A.script("approve.sh", a["code"].lower()).returncode == 0
    g = A.ask("GET", w, host=OUT, head=F("9.9.9.9"))
    c = g.head["Set-Cookie"]
    assert (
        g.json == dict(ok=True)
        and c.startswith("__Host-paper-key=")
        and all(x in c for x in ("Secure", "HttpOnly", "SameSite=Strict", "Path=/"))
        and "Domain" not in c
    )
    first = c.split("=", 1)[1].split(";")[0]
    second = (
        A.ask("GET", w, host=OUT, head=F("9.9.9.9")).head["Set-Cookie"].split("=", 1)[1].split(";")[0]
    )  # the first answer was lost on the way
    assert (
        A.ask("GET", "/api/me", key=first, host=OUT, head=F("9.9.9.9")).code == 401
        and A.ask("GET", "/api/me", key=second, host=OUT, head=F("9.9.9.9")).code == 200
    )
    assert A.ask("GET", w, host=OUT, head=F("9.9.9.9")).code == 410
    assert (
        first.encode() not in (A.keep / "devices.db").read_bytes()
        and second.encode() not in (A.keep / "devices.db").read_bytes()
        and a["wait"].encode() not in (A.keep / "devices.db").read_bytes()
    )
    A.key = second


def t_a_code_ends():
    a = A.ask("POST", "/api/pair").json
    time.sleep(6.5)
    assert (
        "No device waits" in A.script("approve.sh", a["code"]).stdout
        and A.ask("GET", f"/api/pair/{a['wait']}").code == 410
    )


def t_other_names_and_pages():
    for h in ("evil.example", "127.0.0.1", "localhost:1", "documents.example.com.evil.example", ""):
        assert A.ask("GET", "/api/me", head={"Host": h}).code in (400, 403), h
    for o in (None, "null", "https://evil.example", "http://documents.example.com", A.origin):
        assert A.ask("POST", "/api/papers?name=a", b"x", host=OUT, head=F("9.9.9.9"), origin=o).code == 403, o
    assert (
        A.ask("POST", "/api/papers?name=a", b"x", origin="https://documents.example.com").code == 403
        and A.ask("GET", "/api/papers", host=OUT, head=F("9.9.9.9", **{"Sec-Fetch-Site": "cross-site"})).code == 403
    )
    a = A.ask("GET", "/x?y=1", host=OUT, head={"X-Forwarded-Proto": "http"})
    assert a.code == 308 and a.head["Location"] == "https://documents.example.com/x?y=1"
    assert A.ask("POST", "/api/pair", host=OUT, head={"X-Forwarded-Proto": "http"}).code == 403

    def odd(line, more, end, wait=5):  # as the tunnel sends a request without a body, and what must still be refused
        s = socket.create_connection(("127.0.0.1", A.port))
        s.settimeout(wait)
        s.sendall(f"{line} HTTP/1.1\r\nHost: 127.0.0.1:{A.port}\r\nOrigin: {A.origin}\r\n{more}\r\n".encode() + end)
        r = b""
        while k := s.recv(4000):
            r += k
        s.close()
        return r

    C, Z = "Transfer-Encoding: chunked\r\n", b"0\r\n\r\n"
    assert b" 200 " in odd("POST /api/pair", C, Z)[:20]
    for line in ("GET /api/me", "GET /api/papers", "DELETE /api/papers/x"):
        assert b" 401 " in odd(line, C, Z)[:20] and b" 401 " in odd(line, C, b"")[:20], (
            line
        )  # also when the end mark never comes
    for line, more, end in (
        ("POST /api/pair", C, b"2\r\n{}\r\n0\r\n\r\n"),
        ("POST /api/pair", C, b""),
        ("GET /api/me", C, b"5\r\nhello\r\n0\r\n\r\n"),
        ("POST /api/pair", C + "Content-Length: 5\r\n", Z),
        ("POST /api/pair", "Transfer-Encoding: gzip, chunked\r\n", Z),
        ("POST /api/pair", C + C, Z),
    ):
        assert b" 411 " in odd(line, more, end)[:20], (line, more, end)
    r = odd("GET /api/me", C, Z + f"GET /robots.txt HTTP/1.1\r\nHost: 127.0.0.1:{A.port}\r\n\r\n".encode())
    assert r.count(b"HTTP/1.1 ") == 1 and b"Disallow" not in r  # nothing hides behind it
    for bad in (
        b"GET /api/me HTTP/1.1\r\nHost: a\r\nHost: b\r\n\r\n",
        b"FOO / HTTP/1.1\r\nHost: a\r\n\r\n",
        b"\x16\x03\x01 nonsense\r\n\r\n",
        b"GET http://evil/ HTTP/1.1\r\nHost: evil\r\n\r\n",
    ):
        s = socket.create_connection(("127.0.0.1", A.port))
        s.settimeout(5)
        s.sendall(bad)
        r = s.recv(3000)
        assert b"200" not in r[:20] and b"Traceback" not in r, r[:300]
        s.close()


def t_what_every_answer_carries():
    for p in ("/", "/app.js", "/api/me", "/api/papers", "/nothing.js"):
        h = A.ask("GET", p, host=OUT, head=F("9.9.9.9")).head
        assert (
            "script-src 'self'" in h["Content-Security-Policy"]
            and "unsafe" not in h["Content-Security-Policy"]
            and h["X-Content-Type-Options"] == "nosniff"
            and "noindex" in h["X-Robots-Tag"]
            and h["Cache-Control"].startswith("private")
            and h["Strict-Transport-Security"]
            and "Python" not in str(h)
        ), (p, str(h))
    assert (
        "no-store" in A.ask("GET", "/api/papers", host=OUT, head=F("9.9.9.9")).head["Cache-Control"]
        and A.ask("GET", "/robots.txt").raw == b"User-agent: *\nDisallow: /\n"
    )


def t_the_page_and_no_other_file():
    a = A.ask("GET", "/")
    assert a.code == 200 and b"<title>page" in a.raw
    assert (
        A.ask("GET", "/", head={"If-None-Match": a.head["ETag"]}).code == 304
        and A.ask("GET", "/some/place").raw == a.raw
    )
    for p in (
        "/../base.py",
        "/%2e%2e/base.py",
        "/..%2fbase.py",
        "/.hidden.txt",
        "/%2e%2e/real/bank-0.json",
        "/app.js%00.html",
        "//etc/passwd.txt",
        "/base.py",
        "/app.js/",
    ):
        assert A.ask("GET", p).code == 404 or p.endswith("/"), p


def t_an_odd_cookie_beside_the_right_one_hides_nothing():
    k = "__Host-paper-key=" + A.key
    for c in (
        'a="; ' + k,
        "bad cookie; " + k,
        "x=\xe9; " + k,
        k + "; __Host-paper-key=bad",
        "__Host-paper-key=bad; " + k,
        "=; ;;" + k,
    ):
        assert A.ask("GET", "/api/me", key=None, host=OUT, head=F("9.9.9.9", Cookie=c)).code == 200, c
    for c in ("x__Host-paper-key=" + A.key, "paper-key=" + A.key, "__Host-paper-key=" + A.key[:-1]):
        assert A.ask("GET", "/api/me", key=None, host=OUT, head=F("9.9.9.9", Cookie=c)).code == 401, c


def t_one_request_is_one_request():
    """What a proxy could read in two ways is refused, and nothing after it is read."""
    import re

    H = lambda first, more="", body="": (
        f"{first} HTTP/1.1\r\nHost: {OUT}\r\nX-Forwarded-Proto: https\r\nCF-Connecting-IP: 9.9.9.9\r\n{more}\r\n{body}".encode()
    )
    inner = H("GET /robots.txt").decode()

    def answers(b):
        s = socket.create_connection(("127.0.0.1", A.port))
        s.settimeout(1.5)
        s.sendall(b)
        o = b""
        try:
            while x := s.recv(65536):
                o += x
        except (TimeoutError, ConnectionError):
            pass
        s.close()
        return re.findall(rb"HTTP/1\.1 (\d+) ", o)

    for more in (
        "Content-Length: 0000000000000050\r\n",
        "Content-Length: 99999999999999999\r\n",
        "Content-Length: \r\n",
        "Content-Length: +50\r\n",
        "Content-Length: 50, 50\r\n",
        "Content-Length: -1\r\n",
        "Content-Length : 5\r\n",
        "X: a\r\n Content-Length: 5\r\n",
        "Transfer-Encoding: chunked\r\nContent-Length: 5\r\n",
    ):
        assert answers(H("GET /robots.txt", more, inner)) in ([b"400"], [b"411"]), (
            more,
            answers(H("GET /robots.txt", more, inner)),
        )
    assert answers(H("GET /robots.txt") + H("GET /robots.txt", "Connection: close\r\n")) == [b"200", b"200"]


def t_a_stranger_who_never_finishes_holds_no_place():
    """The reviewer's attack: many ask with a body that never comes. The owner is still answered."""
    S = []
    for i in range(300):
        s = socket.create_connection(("127.0.0.1", A.port), timeout=5)
        s.sendall(
            f"GET /api/pair/x HTTP/1.1\r\nHost: {OUT}\r\nX-Forwarded-Proto: https\r\nCF-Connecting-IP: 6.6.6.6\r\nContent-Length: 60000\r\n\r\na".encode()
        )
        S.append(s)
        if i % 60 == 59:
            time.sleep(0.35)
    time.sleep(0.6)
    t = time.time()
    assert A.ask("GET", "/api/papers", host=OUT, head=F("9.9.9.9"), timeout=5).code == 200 and time.time() - t < 2
    a = S[0].recv(4000)
    [s.close() for s in S]
    assert b" 410 " in a[:40] or b" 429 " in a[:40], a[:80]


def t_a_stranger_cannot_fill_the_log():
    n = len(A.log())
    for p in (
        "/?" + "&".join(f"a{i}=1" for i in range(30)),
        "/" + "a" * 300 + ".js",
        "/a%00b.js",
        "/" + "a/" * 200 + "x.js",
        "/[::1",
        "/api/pair/" + "x" * 9000,
        "/api/papers/%ff",
    ):
        assert A.ask("GET", p, host=OUT, head=F("9.9.9.9"), key=None).code in (200, 400, 401, 404, 410), p
    assert len(A.log()) == n, A.log()[n:]


def t_guessing_is_slowed():
    L = [A.ask("GET", "/api/me", key="A" * 43, host=OUT, head=F("7.7.7.7")).code for _ in range(24)]
    assert L[0] == 401 and L[-1] == 429, L
    assert (
        A.ask("GET", "/api/me", key="A" * 43, host=OUT, head=F("7.7.7.8")).code == 401
    )  # another address is not held for it
    assert A.ask("GET", "/api/me", host=OUT, head=F("7.7.7.7")).code == 200  # a right key opens also there
    L = [A.ask("POST", "/api/pair", host=OUT, head=F(f"2001:db8:0:1::{i:x}")).code for i in range(1, 9)]
    assert L == [200] * 6 + [429] * 2, L  # one home, many addresses
    L = [A.ask("POST", "/api/pair", host=OUT, head=F(f"8.8.{i}.8")).code for i in range(70)]
    assert L[-1] == 429 and L.count(200) >= 45, L
    assert A.ask("POST", "/api/pair").code == 200  # a crowd outside never shuts this computer out


def t_shut_out_also_who_has_not_come_yet():
    a = A.ask("POST", "/api/pair").json
    b = A.ask("POST", "/api/pair").json
    assert A.script("approve.sh", a["code"]).returncode == 0
    l = A.script("approve.sh").stdout
    assert "has not come yet" in l and b["code"] in l, l
    n = next(x.split()[0] for x in l.splitlines() if "has not come yet" in x)
    assert (
        "This device is shut out" in A.script("approve.sh", "out", n).stdout
        and A.ask("GET", f"/api/pair/{a['wait']}").code == 410
    )
    assert A.script("approve.sh", b["code"]).returncode == 0
    o = A.script("approve.sh", "out", "all").stdout
    assert "2 shut out" in o, o
    assert A.ask("GET", f"/api/pair/{b['wait']}").code == 410 and "No device may open" in A.script("approve.sh").stdout
    again()


def again():
    a = A.ask("POST", "/api/pair").json
    A.script("approve.sh", a["code"])
    A.key = A.ask("GET", f"/api/pair/{a['wait']}").head["Set-Cookie"].split("=", 1)[1].split(";")[0]
    assert A.ask("GET", "/api/me", host=OUT, head=F("9.9.9.9")).code == 200


def t_shut_out():
    assert A.ask("GET", "/api/me", host=OUT, head=F("9.9.9.9")).code == 200
    assert "1 shut out" in A.script("approve.sh", "out", "all").stdout
    assert (
        A.ask("GET", "/api/me", host=OUT, head=F("9.9.9.9")).code == 401
        and A.script("approve.sh", "out", "zzz").returncode == 1
    )


r = tests(globals())
A.end()
sys.exit(r)
