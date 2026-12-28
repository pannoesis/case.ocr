"""Text, JSON, Word and Excel, read back with other programs (openpyxl, python-docx, LibreOffice)."""

import zipfile
from datetime import date
from xml.dom import minidom
from base import *


def other(code, *a):
    r = subprocess.run(["/usr/bin/python3", "-c", code, *map(str, a)], capture_output=True, text=True, timeout=40)
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(r.stdout)


BOOK = "import openpyxl,sys,json;w=openpyxl.load_workbook(sys.argv[1]);print(json.dumps({s.title:[[(str(c.value) if c.value is not None else None,c.data_type,c.number_format,c.fill.fgColor.rgb=='FFFFF2B3') for c in r] for r in s.iter_rows()] for s in w}))"
WORD = "import docx,sys,json;d=docx.Document(sys.argv[1]);s=d.sections[0];print(json.dumps(dict(paras=[(p.style.name,p.text) for p in d.paragraphs],tables=[[[c.text for c in r.cells] for r in t.rows] for t in d.tables],size=[s.page_width.pt,s.page_height.pt])))"


def odd(n=1):
    """A paper whose cells are chosen to do harm or to lose something."""
    d = folder("ticks")
    p = json.load(open(d / "page-1.json"))
    T = [
        ["Tel.", "Amount", "Note"],
        ["0911223344", "1,250.50", '=HYPERLINK("http://x","y")'],
        ["911223344", "250 ብር", "+1+1"],
        ["251", "15%", "@SUM(A1)"],
        ["1.234", "-7", "-2+3"],
        ["<b>&\"'\x01\x0b", "1,2", "12 March 2024"],
    ]
    r = lambda t, x, y, c=0.99: dict(
        text=t,
        box=[100.0 + 200 * x, 400.0 + 30 * y, 250.0 + 200 * x, 420.0 + 30 * y],
        conf=c,
        eth=False,
        words=[[w, c] for w in t.split()],
        unread=False,
        at=[[100.0 + 200 * x, 250.0 + 200 * x]] * len(t.split()),
    )
    p["blocks"].append(
        dict(
            type="table",
            box=[100, 400, 700, 600],
            n_rows=6,
            n_cols=3,
            head=1,
            cells=[
                dict(row=y, col=x, rows=1, cols=1, runs=[r(t, x, y, 0.5 if (x, y) == (1, 4) else 0.99)], breaks=[])
                for y, R in enumerate(T)
                for x, t in enumerate(R)
            ],
        )
    )
    json.dump(p, open(d / "page-1.json", "w"))
    return d


def t_what_is_a_number_and_what_is_a_date():
    from cells import number, day

    for t, a, v in [
        ("1,940.00", "", "1940.00"),
        ("2016", "", "2016"),
        ("0", "", "0"),
        ("-12.5", "", "-12.5"),
        ("15%", "", "0.15"),
        ("7.5%", "", "0.075"),
        ("1,940.00 ብር", "", "1940.00"),
        ("ETB 200", "", "200"),
        ("$5.20", "", "5.20"),
        ("3", "ቁጥር/No.", "3"),
        ("0.125", "", "0.125"),
    ]:
        assert number(t, a)[0] == v, (t, number(t, a))
    for t, a in [
        ("0911223344", ""),
        ("911223344", ""),
        ("1170048", "ቁጥር/No."),
        ("+5", ""),
        ("007", ""),
        ("1,2", ""),
        ("1.234", ""),
        ("1,23,456", ""),
        ("1.940,00", ""),
        ("12 5", ""),
        ("1e5", ""),
        ("፲፪", ""),
        ("١٢", ""),
        ("12345678901234567", ""),
        ("5 birds", ""),
        ("O95", ""),
        ("", ""),
        ("ብር", ""),
        ("1/2", ""),
    ]:
        assert number(t, a) is None, (t, number(t, a))
    assert (
        day("12 March 2024") == date(2024, 3, 12)
        and day("Mar 12, 2024") == date(2024, 3, 12)
        and day("25/12/2024", foreign=True) == date(2024, 12, 25)
        and day("2024-12-05", foreign=True) == date(2024, 12, 5)
        and day("25/12/2024 G.C.") == date(2024, 12, 25)
        and day("25/12/2024", "ቀን (እ.ኤ.አ)") == date(2024, 12, 25)
    )
    for t in ("18/5/2019", "2016-05-08", "18/5/2019 ዓ.ም", "12/13/2016 E.C.", "7-6-07", "30 February 2024"):
        assert day(t) is None, t
    assert day("3/4/2024", foreign=True) is None and day("18/5/2019 ዓ.ም", foreign=True) is None


def t_excel_nothing_becomes_a_formula_and_no_nought_is_lost():
    f = make(odd(), "xlsx")
    b = other(BOOK, f)
    t = b["Table 1"]
    V = [[c[0] for c in r] for r in t]
    K = [[c[1] for c in r] for r in t]
    assert V[1] == ["0911223344", "1250.5", '=HYPERLINK("http://x","y")'] and K[1] == ["s", "n", "s"], (V, K)
    assert V[2][0] == "911223344" and K[2] == ["s", "n", "s"] and V[2][1] == "250" and "ብር" in t[2][1][2]
    assert V[3][1] == "0.15" and t[3][1][2] == "0%" and K[3][2] == "s"
    assert (V[4][0], K[4][0]) == ("1.234", "s") and K[4][1] == "s" and t[4][1][3] and V[4][1] == "-7", t[4]
    assert K[5][1] == "s" and V[5][2].startswith("2024-03-12") and K[5][2] == "d" and V[5][0] == "<b>&\"'"
    assert b["Check these"][1][:2] and ["Table 1", "B5"] == [c[0] for c in b["Check these"][1][:2]]
    x = zipfile.ZipFile(f).read("xl/worksheets/sheet2.xml").decode()
    assert "<f" not in x.replace("<fo", "") and "quotePrefix" in zipfile.ZipFile(f).read("xl/styles.xml").decode()


def t_excel_of_real_papers():
    b = other(BOOK, make(folder("table-0"), "xlsx"))
    T = b["Table 1"]
    assert sum(float(r[5][0]) for r in T[1:16]) == 358710.0 and [
        r[1][0] for r in b["Fields"] if r[0][0] == "ድምር/Sub Total"
    ] == ["358710.0"], b["Fields"]
    b = other(BOOK, make(folder("bank-0"), "xlsx", False))
    assert "Check these" not in b and not any(c[3] for s in b.values() for r in s for c in r)
    f = {r[0][0]: r[1] for r in b["Fields"]}
    assert f["የሒሳብ ቁጥር/Account No."][:2] == ["1000863217677", "s"] and f["ቀን/Date"][1] == "s"
    b = other(BOOK, make(folder("ticks"), "xlsx"))
    assert b["Fields"][1][1][0] == "ሴት" and "ሴት: ticked" in b["Fields"][1][2][0]


def t_excel_of_a_receipt_adds_up():
    b = other(BOOK, make(folder("till"), "xlsx"))
    s = b["Amounts"]
    V = [[c[0] for c in r] for r in s]
    assert V[0] == ["Item", "Quantity", "Price", "Amount"]
    at = lambda n: next(r for r in s if (r[0][0] or "").startswith(n))
    r = at("የፊት መብራት")
    N = lambda c: (float(c[0]), c[1])
    assert r[1][0] == "8" and N(r[2]) == (1786, "n") and N(r[3]) == (14288, "n"), r
    assert (
        N(at("ወረቀት")[3]) == (2692, "n")
        and at("TAX1")[3][0] == "*14,912.16"
        and at("TAX1")[3][3]
        and at("ጠቅላላ")[3][0] == "*114,326.10"
    ), V  # a sure amount is a number, a doubtful one stays text on yellow
    assert not any("14,288" in (c[0] or "") for r in b["Text"] for c in r) and any(
        r[0][0] == "Amounts" for r in b["Check these"]
    )
    t = [r for r in b["Text"] if r[0][0] == "[unread]"]
    assert t and t[0][0][3] and any(r[3][0] == "not read" for r in b["Check these"]), t
    b = other(BOOK, make(folder("long"), "xlsx"))
    assert "Table 1" in b and "Amounts" not in b


def t_a_signature_is_nothing_to_check():
    p = json.load(open(folder("business") / "page-1.json"))
    import say

    F = [b for b in p["blocks"] if say.signed(b)]
    assert F and p["unread"] == sum(r["unread"] for b in p["blocks"] for r in say.runs(b)) - sum(
        r["unread"] for b in F for r in b["answer"]
    )


def t_word_reads_back():
    w = other(WORD, make(folder("table-0"), "docx"))
    assert (
        ["Heading 1", "ሙከራ የመኪና ጥገና ኃ/የተ/የግ/ማ"] in w["paras"]
        and any(t[1][5] == "9,870.00" for t in w["tables"] if len(t[0]) == 6)
        and [round(v) for v in w["size"]] == [595, 842]
    ), w["paras"][:3]
    for n in ("ticks", "bank-0", "form-0"):
        f = make(folder(n), "docx")
        z = zipfile.ZipFile(f)
        [minidom.parseString(z.read(i)) for i in z.namelist()]
        other(WORD, f)
        x = z.read("word/document.xml").decode()
        assert (
            (x.count('<w14:checked w14:val="1"/>') == 3 and x.count("<w14:checkbox>") == 7)
            if n == "ticks"
            else 'w:val="yellow"' in x
        ), n
        assert (
            'w:val="yellow"' not in zipfile.ZipFile(make(folder(n), "docx", False)).read("word/document.xml").decode()
        )
    x = zipfile.ZipFile(make(odd(), "docx")).read("word/document.xml").decode()
    minidom.parseString(x.encode())
    assert "Ebrima" in zipfile.ZipFile(make(odd(), "docx")).read("word/styles.xml").decode()


def t_word_opens_in_libreoffice():
    d = folder("ticks", fixes={1: {"0.0": {"text": "የልጆች ቅጽ"}}})
    f = make(d, "docx")
    subprocess.run(
        [
            "soffice",
            f"-env:UserInstallation=file://{WORK}/lo",
            "--headless",
            "--convert-to",
            "txt:Text (encoded):UTF8",
            "--outdir",
            str(d / "w"),
            str(f),
        ],
        capture_output=True,
        timeout=50,
    )
    t = (d / "w" / "out.txt").read_text()
    assert "የልጆች ቅጽ" in t and "ኢንሹራንስ" in t and "☒ የለም" in t, t


def t_text_and_json():
    d = folder("bank-0")
    t = make(d, "txt").read_text()
    assert "የሒሳብ ቁጥር/Account No: 1000863217677" in t or "Account No.: 1000863217677" in t, t
    assert "ሜሮን[?]" in t and "[signature]" in t and "[?]" not in make(d, "txt", False).read_text()
    m = make(odd(), "md").read_text()
    assert "\\<b\\>" in m and "| --- | --- | --- |" in m
    j = json.loads(make(d, "json").read_text())
    p = j["pages"][0]
    assert (
        p["doubtful"]
        == 12
        == sum(
            w["doubtful"]
            for b in p["blocks"]
            for q in (b.get("pieces") or [])
            + b.get("label_pieces", [])
            + b.get("answer_pieces", [])
            + b.get("option_pieces", [])
            + [r for c in b.get("cells", []) for r in c["pieces"]]
            for w in q["words"]
        )
    )
    assert j["about"] and "path" not in str(j)[:3000]


r = tests(globals())
sys.exit(r)
