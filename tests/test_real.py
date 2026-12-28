"""The real reader behind the app: three public example pages and a typed PDF, from file to download; its seconds and memory. Needs 4 GB free."""

from base import *

free = int(subprocess.run("free -m | awk 'NR==2{print $7}'", shell=True, capture_output=True, text=True).stdout)
if free < 4096:
    print(f"not run: {free} MB free, 4096 needed")
    sys.exit(2)
if not (APP / "models" / "rec_ethiopic.onnx").exists():
    print("not run: the models are not in models/ (see models/README.md)")
    sys.exit(2)
A = App("real", reader=f"{APP}/reader {APP}/models")
A.key = A.pair()


def t_from_photo_to_word():
    I = [
        A.put(n, open(REAL / f, "rb").read())
        for n, f in (
            ("receipt.jpg", "receipt-0-1.jpg"),
            ("table.jpg", "table-0-1.jpg"),
            ("typed.pdf", "en_am-text.pdf"),
        )
    ]
    for i in I:
        p = A.until(i, seconds=50)
        assert not p["error"] and not p["failed"] and p["words"] > 50, p
    g = A.ask("GET", f"/api/papers/{I[1]}/pages/1").json
    assert g["status"] == "read" and any(b["type"] == "table" for b in g["blocks"]) and g["reader"]["name"]
    assert "358,710.00" in A.ask("GET", f"/api/papers/{I[1]}/export?as=txt").raw.decode()
    for k in ("docx", "xlsx", "pdf"):
        assert A.ask("GET", f"/api/papers/{I[0]}/export?as={k}").code == 200
    assert A.ask("GET", f"/api/papers/{I[2]}/export?as=pdf").raw == open("real/en_am-text.pdf", "rb").read()
    print(*[l for l in A.log().splitlines() if "MB" in l], sep="\n")
    print(
        "the serving process:",
        next(l for l in open(f"/proc/{A.pid()}/status") if l.startswith("VmRSS")).split()[1],
        "kB",
    )


r = tests(globals())
A.end()
sys.exit(r)
