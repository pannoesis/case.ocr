"""What a cell of a table is: a number, a date or text. Only what has one meaning becomes a number or a date; all else stays the text it was."""

import re
from datetime import date

NUMBER = re.compile(r"([+-]?)(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?")
MONEY = {
    "ብር": '#,##0.00" ብር"',
    "birr": '#,##0.00" Birr"',
    "etb": '#,##0.00" ETB"',
    "br": '#,##0.00" Br"',
    "usd": '#,##0.00" USD"',
    "$": '"$"#,##0.00',
    "€": '"€"#,##0.00',
}
IDENTITY = re.compile(
    r"ስልክ|ሞባይል|መለያ|መታወቂያ|ሒሳብ|ሂሳብ|ቁጥር|ኮድ|ሰሌዳ|\b(?:tel|phone|mobile|fax|id|tin|vat|no|nr|ref|code|serial|plate|passport|licen[cs]e|account|acct|a/c|fcn|fs|voucher|cheque|check)\b|\bnumber\b|#",
    re.I,
)
MONTHS = {
    m: i
    for i, w in enumerate(
        (
            "january jan",
            "february feb",
            "march mar",
            "april apr",
            "may",
            "june jun",
            "july jul",
            "august aug",
            "september sept sep",
            "october oct",
            "november nov",
            "december dec",
        ),
        1,
    )
    for m in w.split()
}
WESTERN = re.compile(r"እ\.?\s?ኤ\.?\s?አ|\bG\.?\s?C\b|\bA\.?D\b|Gregorian", re.I)
EASTERN = re.compile(r"ዓ\.?\s?ም|\bE\.?\s?C\b|Ethiopian", re.I)


def ethiopic(t):
    return any("\u1200" <= c <= "\u139f" or "\u2d80" <= c <= "\u2ddf" for c in t)


def number(t, asked=""):
    """(value as written for the file, format) or None. asked: the head of its column, or the question."""
    t = " ".join(t.split())
    f = None
    low = t.lower()
    for w, form in MONEY.items():
        if low.startswith(w) and not low[len(w) : len(w) + 1].isalpha():
            t, f = t[len(w) :].strip(" ."), form
            break
        if low.endswith(w) and not low[-len(w) - 1 : -len(w)].isalpha():
            t, f = t[: -len(w)].strip(), form
            break
    share = t.endswith("%") and not f
    t = t[:-1].strip() if share else t
    m = NUMBER.fullmatch(t)
    if not m or not t.isascii():
        return None
    sign, a, b = m[1], m[2], m[3] or ""
    d = a.replace(",", "")
    grouped = "," in a
    if len(d) > 1 and d[0] == "0":
        return None  # a nought in front belongs to it
    if sign == "+" or len(d) + len(b) > 15:
        return None
    if not grouped and not b and not f and (len(d) >= 9 or len(d) >= 5 and IDENTITY.search(asked)):
        return None  # a telephone, an account, a licence
    if len(b) == 4 and not grouped and d != "0" and len(d) < 4:
        return None  # 1.234: a thousand or a little more than one
    v = ("-" if sign == "-" else "") + d + b
    if share:
        from decimal import Decimal

        return format(Decimal(v) / 100, "f"), "0" + ("." + "0" * (len(b) - 1) if b else "") + "%"
    if f:
        return v, f if b else f.replace("0.00", "0")
    return v, ("#,##0" if grouped else "0") + ("." + "0" * (len(b) - 1) if b else "")


def day(t, asked="", foreign=False):
    """A date of the Western calendar, or None. An Ethiopian date is seven or eight years off and looks the same, so on a paper with
    Fidel a date counts only when it says which calendar it is. foreign: a paper without any Fidel."""
    if EASTERN.search(t) or EASTERN.search(asked):
        return None
    said = bool(WESTERN.search(t) or WESTERN.search(asked))
    s = WESTERN.sub("", t).strip(" .,()")
    y = m = d = 0
    if q := re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?[\s./-]+([A-Za-z]{3,9})\.?,?[\s./-]+(\d{4})", s):
        d, m, y = int(q[1]), MONTHS.get(q[2].lower(), 0), int(q[3])
    elif q := re.fullmatch(r"([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})", s):
        d, m, y = int(q[2]), MONTHS.get(q[1].lower(), 0), int(q[3])
    elif not (said or foreign):
        return None
    elif q := re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", s):
        y, m, d = map(int, q.groups())
    elif q := re.fullmatch(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})", s):
        a, b, y = map(int, q.groups())
        if a > 12 or a == b:
            d, m = a, b
        elif b > 12:
            d, m = b, a
        else:
            return None  # 3/4/2024: which is the month is not known
    if not m or not 1901 <= y <= 2100:
        return None
    try:
        return date(y, m, d)
    except ValueError:
        return None
