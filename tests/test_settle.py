"""What the reader gave, put in order: a leaning slip, pieces given twice, rules that are not writing, names over prices, small second labels."""

import copy
from base import *
import cv2, say, settle, out_text


def page(n):
    p = json.load(open(REAL / f"{n}.json"))[0]
    return p, cv2.imread(str(REAL / f"{n}-{p['n']}.jpg"))


def done(n):
    p, im = page(n)
    im = settle.settle(p, im)
    return p, im


def text(p):
    return out_text.txt({}, [say.fixed(p, {})], False)


ALL = sorted(f.stem for f in REAL.glob("*.json"))


def t_a_leaning_receipt_keeps_every_price_by_its_name():
    p, im = page("till")
    assert "TOTAL *14,912.16" in text(p)  # as the reader joins them: the tax beside the total
    before = im.copy()
    im = settle.settle(p, im)
    L = text(p).splitlines()
    assert im.shape == before.shape and p["straightened"]
    for l in (
        "2 x 1,346.60 *2,692.00",
        "2 x 1,914.00 *3,828,00",
        "TXBL1 *99,414.00",
        "TAX1 15.00% *14,912.16",
        "ጠቅላላ/TOTAL *114,326.10",
        "9 x 2,704,00 *24,336.00",
    ):
        assert l in L, (l, L)
    assert (
        settle.lean(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), [r for b in p["blocks"] for r in say.runs(b)]) is None
    )  # and now it is level
    for b in p["blocks"]:
        for a, c in zip(b["runs"], b["runs"][1:]):
            assert settle.shared(a["box"], c["box"]) > 0, (a, c)


def t_a_level_page_stays_as_it_is():
    for n in ALL:
        if n == "till":
            continue
        p, im = page(n)
        q = settle.level(p, im)
        assert q is im and "straightened" not in p, n


def t_a_page_leaning_either_way_is_found_and_comes_back():
    for n in ("table-0", "en_only", "receipt-0"):
        leans(n)


def leans(n):
    p, im = page(n)
    H, W = im.shape[:2]
    R = [r for b in p["blocks"] for r in say.runs(b)]
    keep = [list(r["box"]) for r in R]
    for a, b in ((0.03, 0.05), (-0.04, -0.03), (0, 0.09)):
        x = np.arange(W, dtype=np.float32)[None].repeat(H, 0)
        y = np.arange(H, dtype=np.float32)[:, None].repeat(W, 1)
        off = lambda v, u: (a + b * (v / H - 0.5)) * (u - W / 2)
        src = y - off(y, x)
        for _ in range(8):
            src = y - off(src, x)
        bad = cv2.remap(im, x, src.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        q = copy.deepcopy(p)
        Q = [r for v in q["blocks"] for r in say.runs(v)]
        for r, k in zip(Q, keep):
            m = (k[1] + k[3]) / 2
            o = off(m, (k[0] + k[2]) / 2)
            e = abs(a + b * (m / H - 0.5)) * (k[2] - k[0]) / 2
            r["box"] = [k[0], k[1] + o - e, k[2], k[3] + o + e]
        settle.level(q, bad)
        far = max(abs(settle.mid(r["box"]) - (k[1] + k[3]) / 2) for r, k in zip(Q, keep))
        assert q.get("straightened") and far < 3, (n, a, b, q.get("straightened"), far)


def t_a_piece_given_twice_is_there_once():
    p, _ = done("asset")
    t = text(p)
    assert "ደህና ደህና" not in t and t.count("ደህና") >= 4
    q, _ = page("business")
    n = q["unread"]
    p, _ = done("business")
    assert p["unread"] < n


def t_words_are_never_lost():
    for n in ALL:
        a, im = page(n)
        W = lambda p: sorted(w[0] for b in p["blocks"] for r in say.runs(b) for w in r["words"])
        x = W(a)
        settle.settle(a, im)
        y = W(a)
        gone = [w for w in set(x) if x.count(w) > y.count(w)]
        assert all(w in y for w in gone) and not [w for w in y if y.count(w) > x.count(w)], (n, gone)


def t_a_rule_is_not_writing():
    p, _ = done("till")
    U = [r["box"] for b in p["blocks"] for r in say.runs(b) if r["unread"]]
    assert len(U) == 1 and U[0][1] < 40, U  # the faint ink at the head stays
    im = np.full((40, 400, 3), 225, np.uint8)
    cv2.putText(im, "abc 12", (10, 30), 0, 1, (30, 30, 30), 2)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    assert not settle.ruled(g, [0, 0, 130, 40]) and not settle.ruled(g, [0, 0, 400, 40])
    im[:] = 225
    im[30:32, ::6] = im[30:32, 1::6] = im[30:32, 2::6] = 40
    assert settle.ruled(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), [0, 0, 400, 40])
    cv2.putText(im, "7", (180, 26), 0, 0.8, (30, 30, 30), 2)
    assert not settle.ruled(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), [0, 0, 400, 40])  # one figure on the line is writing


def t_a_paragraph_stays_whole():
    for n in ("en_only", "letter-0", "en_am-text"):
        a, im = page(n)
        L = [len(b["runs"]) for b in a["blocks"] if b["type"] == "text" and len(b["runs"]) > 1]
        settle.settle(a, im)
        assert L == [len(b["runs"]) for b in a["blocks"] if b["type"] == "text" and len(b["runs"]) > 1], n


def t_the_small_second_label_goes_to_its_question():
    p, _ = done("work")
    S = {say.plain(b["label"], False): say.plain(b["second"], False) for b in p["blocks"] if b["type"] == "field"}
    V = set(S.values())
    for w in ("Full Name", "Sex", "Date of Birth", "Telephone"):
        assert any(w in v for v in V), (w, S)
    p, _ = done("business")
    t = text(p)
    assert "Licence No.: 3886372486" in t and "Trade Name: ሔራን" in t, t


def t_lines_with_amounts():
    p, _ = done("till")
    q = say.fixed(p, {})
    a = q["amounts"]
    T = [[say.plain(say.piece(q, c), False) for c in r] for r in a["rows"]]
    assert a["cols"] == ["Item", "Quantity", "Price", "Amount"]
    for r in (
        ["ወረቀት A4", "2", "1,346.60", "*2,692.00"],
        ["የፊት መብራት", "8", "1,786.00", "*14,288.00"],
        ["TAX1 15.00%", "", "", "*14,912.16"],
        ["ጠቅላላ/TOTAL", "", "", "*114,326.10"],
    ):
        assert r in T, (r, T)
    assert all(
        say.fixed(page(n)[0], {})["amounts"] is None for n in ("letter-0", "en_only", "form-0", "ticks", "table-0")
    )


if __name__ == "__main__":
    sys.exit(tests(globals()))
