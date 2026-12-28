"""Stops in the middle: of the reader, of the app, of a file on its way, of a paper being read."""

import signal, threading
from base import *

A = App("crash", OCR_PAGE_TIME=4)
A.key = A.pair()


def t_a_page_that_ends_or_holds_the_reader():
    i, j, k = A.put("crash.png", png(333)), A.put("hang.png", png(334)), A.put("good.png", png())
    assert A.until(k, seconds=45)["failed"] == 0
    p, q = A.until(i, seconds=45), A.until(j, seconds=45)
    assert p["failed"] == 1 and q["failed"] == 1 and not p["error"]
    assert (
        A.ask("GET", f"/api/papers/{i}/pages/1").json["message"] == "This page could not be read."
        and "too long" in A.ask("GET", f"/api/papers/{j}/pages/1").json["message"]
        and "could not be read" in A.ask("GET", f"/api/papers/{i}/export?as=txt").raw.decode()
    )
    for x in ("docx", "xlsx", "pdf", "md", "json"):
        assert A.ask("GET", f"/api/papers/{i}/export?as={x}").code == 200, x


def t_the_reader_is_killed_and_comes_back():
    r = next(
        int(p)
        for p in subprocess.run(
            ["pgrep", "-P", str(A.pid()), "-f", "server/read.py"], capture_output=True, text=True
        ).stdout.split()
    )
    os.kill(r, 9)
    i = A.put("next.png", png())
    p = A.until(i)
    assert p["failed"] == 0 and p["done"] == 1


def t_the_app_is_killed_in_the_middle():
    import test_pdf

    i = A.put("slow.pdf", test_pdf.blank(*[(336, 200)] * 6))
    q = A.put("waits.png", png())
    A.ask("GET", "/api/papers")
    A.until(i, lambda p: p["done"] >= 2)
    f = A.ask("POST", f"/api/papers/{i}/pages/1/fix", dict(block=0, run=0, text="አዲስ"))
    assert f.code == 200
    s = socket.create_connection(("127.0.0.1", A.port))
    s.sendall(
        f"POST /api/papers?name=cut HTTP/1.1\r\nHost: 127.0.0.1:{A.port}\r\nOrigin: {A.origin}\r\nCookie: paper-key={A.key}\r\nContent-Length: 5000\r\n\r\nabc".encode()
    )
    time.sleep(0.4)
    assert len(list(A.keep.glob("papers/*/file.new"))) == 1
    kids = [
        int(p) for p in subprocess.run(["pgrep", "-P", str(A.pid())], capture_output=True, text=True).stdout.split()
    ]
    assert kids
    os.kill(A.pid(), 9)
    time.sleep(0.5)
    assert not any(os.path.exists(f"/proc/{k}") and "server" in open(f"/proc/{k}/cmdline").read() for k in kids), (
        "a helper stayed"
    )
    (d := next(A.keep.glob(f"papers/{i}")) / "page-6.json").write_text("{half")
    (A.keep / "papers" / q / "paper.json").write_text("{half")
    os.mkdir(A.keep / "papers" / "gone-20261228-000000-00000000")
    assert "runs:" in A.start()
    assert "already" in A.script("start.sh").stdout
    p = A.until(i)
    assert p["done"] == 6 and p["failed"] == 0 and p["name"] == "slow.pdf" and p["fixed"] == 1
    assert (
        A.ask("GET", f"/api/papers/{i}/pages/1").json["blocks"][0]["runs"][0]["text"] == "አዲስ"
        and A.ask("GET", f"/api/papers/{i}/pages/6").json["words"] == 13
    )
    q = A.until(q)
    assert q["done"] == 1 and q["name"] == "Paper"
    assert (
        not list(A.keep.glob("papers/gone-*"))
        and not list(A.keep.glob("papers/*/*.new"))
        and all((x / "file").is_file() for x in A.keep.glob("papers/*"))
    )


def t_a_file_that_stops_on_the_way():
    n = len(list(A.keep.glob("papers/*")))
    s = socket.create_connection(("127.0.0.1", A.port))
    s.sendall(
        f"POST /api/papers?name=cut HTTP/1.1\r\nHost: 127.0.0.1:{A.port}\r\nOrigin: {A.origin}\r\nCookie: paper-key={A.key}\r\nContent-Length: 5000\r\n\r\nabc".encode()
    )
    time.sleep(0.3)
    s.close()
    time.sleep(0.5)
    assert len(list(A.keep.glob("papers/*"))) == n


def t_deleted_while_it_is_read():
    import test_pdf

    i = A.put("slow.pdf", test_pdf.blank(*[(336, 200)] * 5))
    A.until(i, lambda p: p["done"] >= 1)
    assert A.ask("DELETE", f"/api/papers/{i}").code == 200
    j = A.put("then.png", png())
    assert A.until(j)["failed"] == 0
    time.sleep(0.5)
    assert not list(A.keep.glob(f"papers/*{i}*"))


def t_a_photo_does_not_wait_for_a_long_paper():
    import test_pdf

    i = A.put("slow.pdf", test_pdf.blank(*[(336, 200)] * 8))
    A.until(i, lambda p: p["done"] >= 1)
    j = A.put("photo.png", png())
    A.until(j)
    assert A.paper(i)["busy"]
    assert A.ask("GET", f"/api/papers/{i}/pages/8").json["wait"] is True
    t = A.ask("GET", f"/api/papers/{i}/export?as=txt").raw.decode()
    assert "[This page is not read yet.]" in t
    A.ask("DELETE", f"/api/papers/{i}")


def t_another_reader_by_one_line():
    A.read_with(f"{HERE}/fake better")
    i = A.put("b.png", png())
    A.until(i)
    m = A.ask("GET", "/api/me").json["reader"]
    assert m["name"] == "better", m
    A.read_with("/nowhere at-all")
    i = A.put("c.png", png())
    assert (
        A.until(i)["failed"] == 0 and A.ask("GET", "/api/me").json["reader"]["name"] == "better"
    )  # a wrong line does not stop the reading


def t_stop_and_stop_again():
    p = A.pid()
    assert "Stopped" in A.stop() and not os.path.exists(f"/proc/{p}") and "does not run" in A.stop()
    A.start()
    assert A.ask("GET", "/api/me").code == 200


r = tests(globals())
A.end()
sys.exit(r)
