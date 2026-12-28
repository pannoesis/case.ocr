"""Open to visitors: anyone gets in at once, and nobody finds a paper that is not theirs."""

import sqlite3
import threading

from base import *

OUT = "documents.example.com"
A = App("open", OCR_OPEN=1, OCR_VISIT_PAPERS=3, OCR_VISIT_WAITING=2, OCR_VISIT_FILE=300000, OCR_VISIT_PAGES=2)
S = json.loads((APP / "samples" / "samples.json").read_text())


def visit(ip="1.1.1.1"):
    a = A.ask("POST", "/api/visit", key=None, host=OUT, head={"CF-Connecting-IP": ip, "X-Forwarded-Proto": "https"})
    assert a.code == 200, a.raw
    c = a.head["Set-Cookie"]
    assert c.startswith("__Host-") and "HttpOnly" in c and "SameSite=Strict" in c
    return c.split("=", 1)[1].split(";")[0]


def ask(k, m, p, body=None):
    return A.ask(m, p, body, key=k)


def t_a_stranger_is_told_the_door_is_open():
    a = A.ask("GET", "/api/me", key=None)
    assert a.code == 401 and a.json["open"] is True


def t_each_finds_only_their_own():
    global one, two, papers
    A.key, one, two = A.pair(), visit(), visit()
    papers = {}
    for n, k in dict(own=A.key, one=one, two=two).items():
        a = ask(k, "POST", f"/api/papers?name={n}.png", png())
        assert a.code == 200, a.raw
        papers[n] = a.json["id"]
    A.until(papers["own"])
    for n, k in dict(own=A.key, one=one, two=two).items():
        t = time.time()
        while any(p["busy"] for p in ask(k, "GET", "/api/papers").json["papers"]) and time.time() - t < 20:
            time.sleep(0.1)
        assert [p["id"] for p in ask(k, "GET", "/api/papers").json["papers"]] == [papers[n]], n
    never = "20261228-000000-00000000"
    for mine, k in dict(own=A.key, one=one, two=two).items():
        for whose, i in papers.items():
            for m, end, body in [
                ("GET", "", None),
                ("GET", "/pages/1", None),
                ("GET", "/picture/1", None),
                ("GET", "/original/1", None),
                ("GET", "/export?as=txt", None),
                ("GET", "/export?as=pdf", None),
                ("POST", "/name", dict(name="taken")),
                ("POST", "/pages/1/fix", dict(block=0, run=0, word=0, text="x")),
            ]:
                a = ask(k, m, f"/api/papers/{i}{end}", body)
                if mine == whose and m == "GET":
                    assert a.code == 200, (mine, end, a.code, a.raw)  # the address is a real one
                if mine != whose:  # and the answer does not even say that there is such a paper
                    b = ask(k, m, f"/api/papers/{never}{end}", body)
                    assert a.code == b.code >= 400 and a.raw == b.raw, (mine, whose, m, end, a.code, a.raw, b.raw)
            if mine != whose:
                assert ask(k, "DELETE", f"/api/papers/{i}").code == 404
    assert all(
        ask(k, "GET", f"/api/papers/{papers[n]}").code == 200 for n, k in dict(own=A.key, one=one, two=two).items()
    )


def t_news_reaches_only_the_one_it_is_about():
    import http.client

    heard = {}

    def ear(n, k):
        c = http.client.HTTPConnection("127.0.0.1", A.port, timeout=4)
        c.request("GET", "/api/events", headers={"Host": f"127.0.0.1:{A.port}", "Cookie": "paper-key=" + k})
        r, b = c.getresponse(), b""
        try:
            while True:
                b += r.read1(4096)
        except OSError:
            heard[n] = b.decode()

    T = [threading.Thread(target=ear, args=a) for a in (("own", A.key), ("one", one), ("two", two))]
    [t.start() for t in T]
    time.sleep(1)
    i = ask(one, "POST", "/api/papers?name=secret.png", png()).json["id"]
    time.sleep(1.2)
    assert ask(one, "DELETE", f"/api/papers/{i}").code == 200
    [t.join() for t in T]
    assert i in heard["one"] and "gone" in heard["one"], heard
    assert i not in heard["own"] and i not in heard["two"] and "secret" not in heard["own"] + heard["two"]


def t_a_visitor_has_limits():
    a = ask(two, "GET", "/api/me").json
    assert a["visitor"] and a["limits"]["pages"] == 2 and a["limits"]["hours"] == 24
    assert not ask(A.key, "GET", "/api/me").json["visitor"]
    assert ask(two, "POST", "/api/papers?name=x.png", b"0" * 300001).code == 413
    three = visit()
    for n in range(3):
        a = ask(three, "POST", "/api/samples/" + S[n]["id"])
        assert a.code == 200, a.raw
    a = ask(three, "POST", "/api/samples/" + S[3]["id"])
    assert a.code == 429 and "3 papers" in a.json["error"], a.raw
    assert ask(three, "POST", "/api/papers?name=x.png", png()).code == 429
    assert ask(three, "POST", "/api/samples/" + S[0]["id"]).code == 200  # there already: opened again


def t_a_sample_is_a_paper_of_ones_own():
    four = visit()
    L = ask(four, "GET", "/api/samples").json["samples"]
    assert len(L) == 10 and all(set(s) == {"id", "title", "note"} for s in L)
    assert ask(four, "GET", f"/api/samples/{L[0]['id']}/picture").head["Content-Type"] == "image/jpeg"
    assert ask(four, "POST", "/api/samples/../../keep").code == 404
    i = ask(four, "POST", "/api/samples/" + L[0]["id"]).json["id"]
    p = ask(four, "GET", f"/api/papers/{i}/pages/1")
    assert p.code == 200 and p.json["blocks"]
    for kind in ("txt", "docx", "pdf", "json"):
        a = ask(four, "GET", f"/api/papers/{i}/export?as={kind}")
        assert a.code == 200 and len(a.raw) > 300, (kind, a.code, a.raw[:200])
    assert ask(four, "DELETE", f"/api/papers/{i}").code == 200
    assert (APP / "samples" / L[0]["id"] / "file").exists()  # the sample itself stays


def t_too_many_visits_wait():
    codes = [
        A.ask(
            "POST", "/api/visit", key=None, host=OUT, head={"CF-Connecting-IP": "6.6.6.6", "X-Forwarded-Proto": "https"}
        ).code
        for _ in range(61)
    ]
    assert codes[:60] == [200] * 60 and codes[60] == 429
    visit("7.7.7.7")  # another address is not held up


def t_another_page_cannot_open_the_door():
    a = A.ask("POST", "/api/visit", key=None, origin="https://evil.example", host=OUT)
    assert a.code in (400, 403), a.code


def t_the_owner_list_counts_visitors_only():
    s = A.script("approve.sh").stdout
    assert "Visitors in the last day:" in s and s.count("let in") <= 2, s


def t_a_visitors_paper_is_gone_after_its_time():
    A.stop()
    A.env["OCR_VISIT_LIFE"] = "2"
    A.start()
    t = time.time()
    left = lambda: sorted(d.name for d in (A.keep / "papers").iterdir())
    while left() != [papers["own"]] and time.time() - t < 12:
        time.sleep(0.2)
    assert left() == [papers["own"]], left()
    assert ask(A.key, "GET", f"/api/papers/{papers['own']}").code == 200


def t_closed_again_it_lets_nobody_in():
    A.stop()
    A.env["OCR_OPEN"] = "0"
    A.start()
    a = A.ask("GET", "/api/me", key=None)
    assert a.code == 401 and a.json["open"] is False
    assert A.ask("POST", "/api/visit", key=None).code in (401, 404)


bad = tests(globals())
A.end()
sys.exit(bad)
