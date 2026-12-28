"""Every route, from a new device to a deleted paper."""

import threading
from base import *

A = App("papers")


def t_let_in():
    assert A.ask("GET", "/api/me").code == 401 and A.ask("GET", "/api/me").json["name"]
    A.key = A.pair(head={"User-Agent": "Mozilla/5.0 (Linux; Android 14) Chrome/140 Mobile Safari/537"})
    m = A.ask("GET", "/api/me").json
    assert m["device"] == "Android phone, Chrome" and m["name"], m


def t_a_paper_from_file_to_page():
    global I
    I = A.put("ደረሰኝ 1.png", png())
    p = A.until(I)
    assert (
        p["count"] == p["done"] == 1
        and p["unsure"] == 1
        and p["name"] == "ደረሰኝ 1.png"
        and p["kind"] == "picture"
        and p["stage"] == "read"
        and not p["error"]
    ), p
    g = A.ask("GET", f"/api/papers/{I}/pages/1").json
    assert g["blocks"][1]["answer"][0]["words"][0] == ["አበበ", 0.6] and g["fixed"] == 0
    r = g["blocks"][1]["answer"][0]
    assert r["run"] == 1 and len(r["at"]) == 2 and g["blocks"][1]["block"] == 1
    assert A.ask("GET", "/api/me").json["reader"] == dict(name="models", id="00000000")
    e = A.ask("GET", f"/api/papers/{I}").json
    assert (
        e["pages"] == {"1": dict(status="read", unsure=1, unread=1, fixed=0, wrong=0)}
        and e["now"] == 0
        and e["name"] == p["name"]
    ), e
    for n in ("0", "2", "x", "1.5", "-1", "%2e%2e", "١"):
        assert (
            A.ask("GET", f"/api/papers/{I}/pages/{__import__('urllib.parse').parse.quote(n, safe='%')}").code == 404
        ), n


def t_pictures():
    from PIL import Image
    import io

    for k in ("picture", "original"):
        a = A.ask("GET", f"/api/papers/{I}/{k}/1")
        assert (
            a.code == 200
            and a.head["Content-Type"] == "image/jpeg"
            and "no-store" in a.head["Cache-Control"]
            and Image.open(io.BytesIO(a.raw)).size == (400, 150)
        )
        assert Image.open(io.BytesIO(A.ask("GET", f"/api/papers/{I}/{k}/1?w=200").raw)).size == (240, 90)
        assert Image.open(io.BytesIO(A.ask("GET", f"/api/papers/{I}/{k}/1?w=9999999").raw)).size == (400, 150)
    assert (
        A.ask("GET", f"/api/papers/{I}/picture/2").code == 404
        and A.ask("GET", f"/api/papers/{I}/picture/1?w=abc").code == 200
    )


def t_corrections():
    f = f"/api/papers/{I}/pages/1/fix"
    a = A.ask("POST", f, dict(block=1, run=1, word=0, text="አበራ"))
    p = a.json["page"]
    r = p["blocks"][1]["answer"][0]
    assert (
        r["words"][0] == ["አበራ", 1, "አበበ"]
        and r["fixed"]
        and r["read"] == "አበበ ከበደ"
        and r["text"] == "አበራ ከበደ"
        and p["unsure"] == 0
        and p["fixed"] == 1
    ), r
    assert A.paper(I)["unsure"] == 0 and A.paper(I)["fixed"] == 1
    p = A.ask("POST", f, dict(block=3, run=4, text="አጠቃላይ ድምር")).json["page"]
    assert (
        p["unread"] == 0
        and p["blocks"][3]["cells"][4]["runs"][0]["text"] == "አጠቃላይ ድምር"
        and len(p["blocks"][3]["cells"][4]["runs"][0]["at"]) == 2
    )  # the piece nobody could read
    p = A.ask("POST", f, dict(block=3, run=4, word=1, text="ዋጋ")).json["page"]
    assert p["blocks"][3]["cells"][4]["runs"][0]["text"] == "አጠቃላይ ዋጋ"
    p = A.ask("POST", f, dict(block=0, run=0, word=1, text="")).json["page"]
    assert p["blocks"][0]["runs"][0]["text"] == "ደረሰኝ"
    t = A.ask("GET", f"/api/papers/{I}/export?as=txt").raw.decode()
    assert "ስም: አበራ ከበደ" in t and "[?]" not in t.replace("[?] ሴት", "") and "አጠቃላይ ዋጋ" in t and "Receipt" not in t, t
    j = A.ask("GET", f"/api/papers/{I}/export?as=json").json
    w = j["pages"][0]["blocks"][1]["answer_pieces"][0]["words"][0]
    assert w["read"] == "አበበ" and w["corrected"] and j["pages"][0]["blocks"][1]["answer"] == "አበራ ከበደ"
    for b in (
        dict(block=9, run=0, text="x"),
        dict(block=1, run=9, text="x"),
        dict(block=-1, run=0, text="x"),
        dict(block=1, run=1, word=7, text="x"),
    ):
        assert A.ask("POST", f, b).code == 404, b
    for b in (
        dict(block="1", run=0, text="x"),
        dict(block=True, run=0, text="x"),
        dict(block=1, run=1),
        dict(block=1, run=1, text=5),
        dict(block=1, run=1, text="x" * 2001),
        b"[1]",
        b"{",
        b"[" * 60000,
    ):
        assert A.ask("POST", f, b).code == 400, b
    A.ask("DELETE", f, dict(block=1, run=1, word=0))
    A.ask("DELETE", f, dict(block=3, run=4))
    p = A.ask("DELETE", f, dict(block=0, run=0)).json["page"]
    assert p["fixed"] == 0 and p["unsure"] == 1 and p["blocks"][1]["answer"][0]["words"][0] == ["አበበ", 0.6]


def t_marked_as_wrong_without_typing():
    f = f"/api/papers/{I}/pages/1/fix"
    mark = lambda **k: A.ask("POST", f, k)
    p = mark(block=1, run=1, word=0, wrong=True).json["page"]
    r = p["blocks"][1]["answer"][0]
    assert r["wrong"] == [0] and r["words"][0] == ["አበበ", 0.6] and "fixed" not in r, r
    assert p["wrong"] == 1 and p["unsure"] == 0 and p["fixed"] == 0  # known to be wrong: not counted twice
    assert mark(block=1, run=1, word=0, wrong=True).json["page"]["wrong"] == 1  # touched on two devices
    assert A.paper(I)["wrong"] == 1 and A.paper(I)["unsure"] == 0
    txt = lambda **q: A.ask(
        "GET", f"/api/papers/{I}/export?as=txt" + "".join(f"&{k}={v}" for k, v in q.items())
    ).raw.decode()
    assert "አበበ[wrong] ከበደ" in txt(), txt()
    w = A.ask("GET", f"/api/papers/{I}/export?as=json").json["pages"][0]
    assert w["marked_wrong"] == 1 and w["blocks"][1]["answer_pieces"][0]["words"][0]["wrong"] is True
    for k in ("docx", "xlsx", "pdf", "md"):
        assert A.ask("GET", f"/api/papers/{I}/export?as={k}").code == 200, k
    p = A.ask("POST", f, dict(block=1, run=1, word=0, text="አበራ")).json["page"]  # put right: the mark goes
    assert p["wrong"] == 0 and "wrong" not in p["blocks"][1]["answer"][0]
    A.ask("DELETE", f, dict(block=1, run=1, word=0))
    p = mark(block=1, wrong=True).json["page"]  # the whole answer
    assert p["wrong"] == 1 and p["blocks"][1]["wrong"] and p["blocks"][1]["answer"][0]["wrong"] is True
    assert "አበበ[wrong] ከበደ[wrong]" in txt()
    assert mark(block=1, wrong=False).json["page"]["wrong"] == 0
    p = mark(block=3, run=4, wrong=True).json["page"]  # a piece that was not read
    assert p["wrong"] == 1 and p["unread"] == 0
    p = mark(block=3, run=4, wrong=False).json["page"]
    assert p["wrong"] == 0 and p["unread"] == 1 and p["unsure"] == 1
    for k in (
        dict(block=9),
        dict(block=0),
        dict(block=1, run=9),
        dict(block=1, run=1, word=9),
    ):  # a mark on a question only, or a place
        assert mark(**k, wrong=True).code == 404, k
    for k in (dict(block=1, word=0), dict(block="1"), dict(block=1, run=1, text="x"), dict(block=1, run=True)):
        assert mark(**k, wrong=True).code == 400, k
    assert mark(block=1, wrong=1).code == 400
    assert (
        "አበበ[?]" in A.ask("GET", f"/api/papers/{I}/export?as=txt").raw.decode()
        and "[?] ሴት" in A.ask("GET", f"/api/papers/{I}/export?as=txt&marks=0").raw.decode()
        and "አበበ ከበደ" in A.ask("GET", f"/api/papers/{I}/export?as=txt&marks=0").raw.decode()
    )


def t_not_words_but_a_signature_or_nothing():
    f = f"/api/papers/{I}/pages/1/fix"
    n = A.paper(I)["unread"]
    assert n == 1
    for k in ("signature", "nothing"):
        a = A.ask("POST", f, {"block": 3, "run": 4, "as": k})
        assert a.code == 200, a.raw
        p = a.json["page"]
        r = p["blocks"][3]["cells"][4]["runs"][0]
        assert p["unread"] == 0 and r["as"] == k and r["fixed"] and not r["words"] and A.paper(I)["unread"] == 0, r
        t = A.ask("GET", f"/api/papers/{I}/export?as=txt").raw.decode()
        assert ("[signature]" in t) == (k == "signature") and "[unread]" not in t
        for d in ("docx", "xlsx", "pdf", "json", "md"):
            assert A.ask("GET", f"/api/papers/{I}/export?as={d}").code == 200, d
    for b in (
        {"block": 3, "run": 4, "as": "x"},
        {"block": 3, "run": 4, "word": 0, "as": "nothing"},
        {"block": 3, "run": 4, "as": 1},
    ):
        assert A.ask("POST", f, b).code == 400, b
    assert A.ask("DELETE", f, dict(block=3, run=4)).json["page"]["unread"] == 1


def t_a_broken_name():
    i = A.put("x.png", png())
    A.until(i)
    a = A.ask("POST", f"/api/papers/{i}/name", b'{"name":"a\\ud83d b"}')
    assert a.code == 200 and a.json["name"] == "a  b", a.raw
    assert (
        A.ask("GET", "/api/papers").code == 200
        and A.ask("GET", f"/api/papers/{i}/export?as=txt").code == 200
        and A.ask("DELETE", f"/api/papers/{i}").code == 200
    )


def t_every_download():
    for k, m in dict(
        txt="text/plain",
        md="text/markdown",
        json="application/json",
        docx="wordprocessingml.document",
        xlsx="spreadsheetml.sheet",
        pdf="application/pdf",
    ).items():
        a = A.ask("GET", f"/api/papers/{I}/export?as={k}")
        assert (
            a.code == 200
            and m in a.head["Content-Type"]
            and "attachment" in a.head["Content-Disposition"]
            and f"%201.{k}" in a.head["Content-Disposition"]
            and a.raw
        ), (k, a.code, a.raw[:200], A.log()[-300:])
    assert (
        A.ask("GET", f"/api/papers/{I}/export?as=exe").code == 404
        and A.ask("GET", f"/api/papers/{I}/export").code == 404
        and not list(A.keep.glob("papers/*/out-*"))
    )


def t_two_devices_and_events():
    b = A.pair(head={"User-Agent": "Mozilla/5.0 (iPhone) Safari/605"})
    got = []
    import http.client

    c = http.client.HTTPConnection("127.0.0.1", A.port, timeout=20)
    c.request("GET", "/api/events", headers={"Cookie": f"paper-key={b}"})
    r = c.getresponse()
    assert r.status == 200 and r.headers["Content-Type"].startswith("text/event-stream")

    def hear():
        try:
            for l in r:
                if l.startswith(b"data: "):
                    got.append(json.loads(l[6:]))
        except (OSError, ValueError, AttributeError):
            pass

    T = threading.Thread(target=hear, daemon=True)
    T.start()
    i = A.put("two.png", png())
    A.until(i)
    assert any(p["id"] == i for p in A.ask("GET", "/api/papers", key=b).json["papers"])
    time.sleep(0.5)
    s = [g.get("stage") for g in got if g["id"] == i]
    assert s[-1] == "read" and "reading" in s, s
    assert (
        A.ask("POST", f"/api/papers/{i}/name", dict(name="  የኔ/paper\n ")).json["name"] == "የኔ paper"
        and A.ask("POST", f"/api/papers/{i}/name", dict(name=" ")).code == 400
    )
    a = A.ask("DELETE", f"/api/papers/{i}", key=b)
    assert a.json == dict(ok=True) and not list(A.keep.glob(f"papers/*{i}*"))
    time.sleep(0.3)
    assert got[-1] == dict(id=i, gone=True) and A.ask("GET", f"/api/papers/{i}/pages/1").code == 404
    out = A.script("approve.sh").stdout
    n = next(l.split()[0] for l in out.splitlines() if "iPhone" in l)
    assert "shut out" in A.script("approve.sh", "out", n).stdout
    assert A.ask("GET", "/api/papers", key=b).code == 401 and A.ask("GET", "/api/papers").code == 200
    j = A.put("after.png", png())
    A.until(j)
    T.join(17)
    assert not T.is_alive() and not any(g["id"] == j for g in got)  # its open line ends too


def t_nothing_of_a_paper_in_the_log():
    i = A.put("ምስጢር.png", png(338))
    p = A.until(i)
    assert (
        p["failed"] == 1 and A.ask("GET", f"/api/papers/{i}/pages/1").json["message"] == "This page could not be read."
    )
    assert A.ask("GET", f"/api/papers/{i}/picture/1").code == 200
    l = A.log()
    assert "RuntimeError at" in l and not any(w in l for w in ("ምስጢር", "secret", "two.png", "ደረሰኝ", I)), l


def t_only_the_kind_of_an_error_is_logged():
    import read

    assert (
        read.kind("This page could not be read (KeyError: 'x (አበበ ከበደ').") == "KeyError"
        and "አበበ" not in read.kind("This page could not be read (አበበ (x): ከበደ).")
        and read.kind("something else") == "of an unknown kind"
    )


def t_the_log_is_turned_over_while_it_runs():
    B = App("log", OCR_LOG=600)
    B.key = B.pair()
    [B.until(B.put(f"{i}.png", png())) for i in range(12)]
    time.sleep(0.3)
    assert (
        (B.keep / "log").stat().st_size < 1200
        and (B.keep / "log.old").exists()
        and "a page read" in B.log() + (B.keep / "log.old").read_text()
        and not (B.keep / "log").stat().st_mode & 0o077
    )
    B.end()


def t_files_are_private():
    assert all(not (f.stat().st_mode & 0o077) for f in [A.keep, *A.keep.rglob("*")]), [
        f for f in A.keep.rglob("*") if f.stat().st_mode & 0o077
    ]


r = tests(globals())
A.end()
sys.exit(r)
