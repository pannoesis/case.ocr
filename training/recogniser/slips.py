"""Three kinds of small Ethiopian papers, a line at a time, for gen.py's own damage chain.

  till   a till slip off a thermal or dot printer: letters of even width, slashed or dotted noughts, stars, long gaps
  book   a receipt or invoice book: printed Amharic and English, filled in with a pen, in ruled cells
  card   an identity card or licence: pale labels, bold names, two calendars with a bar between, a number on a barcode

s = Slips(gen); ink, text, by_hand = s.line(); s.more: the same ink before it faded or blurred, and the ink of other lines of text on the page. What is on the paper and is no text of this line (rules, cell walls, the lines above and
below, a barcode, the pattern) goes to gen.frame. gen.pale, where set, is how much darker than the paper the ink is, in grey levels.
A rule between two cells is a rule, not a letter: "340" and "25" either side of it are "340 25". The bar of a card, as high as its
letters, is the letter "|".
All people, firms and numbers are made up. held=True draws from the writers, fonts, names and firms no training line has (the test set).
"""

import copy
import os
import zlib

import cv2
import numpy as np
from PIL import Image, ImageDraw

from training.recogniser.draw import EM, elastic, smooth_noise
from training.recogniser.text import OFFICES, words

from indra_ocr.rec_preproc import PAD_X, PAD_Y, crop_line
from training.recogniser.straight import LAST

from training.config import DATA

TALL, BASE, CAP = EM * 4, EM * 2, 46  # a canvas with room for the line below; where letters stand; a capital's height
T = "/usr/share/fonts/truetype/"
MONO = [
    T + p
    for p in """dejavu/DejaVuSansMono.ttf|dejavu/DejaVuSansMono-Bold.ttf|liberation/LiberationMono-Regular.ttf|liberation/LiberationMono-Bold.ttf|ubuntu/UbuntuMono[wght].ttf|
ubuntu/UbuntuSansMono[wght].ttf|inconsolata/Inconsolata.otf|freefont/FreeMonoBold.ttf|noto/NotoMono-Regular.ttf|msttcorefonts/Courier_New_Bold.ttf""".replace(
        "\n", ""
    ).split("|")
]
MONO_HELD = [T + "noto/NotoSansMono-Regular.ttf", T + "noto/NotoSansMono-Bold.ttf", T + "msttcorefonts/Andale_Mono.ttf"]
SANS = [
    T + p
    for p in """dejavu/DejaVuSans.ttf|dejavu/DejaVuSans-Bold.ttf|dejavu/DejaVuSansCondensed-Bold.ttf|liberation/LiberationSans-Regular.ttf|liberation/LiberationSans-Bold.ttf|ubuntu/Ubuntu[wdth,wght].ttf|lato/Lato-Regular.ttf|lato/Lato-Bold.ttf""".replace(
        "\n", ""
    ).split("|")
]
SANS_HELD = [T + "noto/NotoSans-Regular.ttf", T + "noto/NotoSans-Bold.ttf"]
SERIF = [
    T + "liberation/LiberationSerif-Regular.ttf",
    T + "liberation/LiberationSerif-Bold.ttf",
    T + "dejavu/DejaVuSerif.ttf",
    T + "liberation/LiberationSerif-Italic.ttf",
]
SERIF_HELD = [T + "noto/NotoSerif-Regular.ttf", T + "noto/NotoSerif-Bold.ttf"]
ETH_HELD = (
    "NotoSansEthiopic-ExtraCondensed",
    "NotoSerifEthiopic-Regular",
    "EthiopicLessan",
    "Shiromeda-Bold",
    "Tayitu",
    "MulatAwash",
    "A0AddisAbeba",
    "WaldbaHiwua",
)
HAND_HELD = ("Adwa-Reg", "WaldbaTint")

SHOW = ("Seat", "Loga ", "Jegena", "Selam ")  # poster types: no office prints with them, and small they close up
TIGHT = ("Condensed", "zamaric", "ADIL", "Fantuwua", "Tint", "Tera", "Yebse")  # room for no more than their own stroke

SUB = "BOLE ARADA KIRKOS LIDETA GULELE N/SILK KOLFE AKAKI ADDIS-KETEMA LEMI-KURA".split()
TRADE = "TRADING|GENERAL TRADING|SUPERMARKET|PHARMACY|HOTEL|CAFE & RESTAURANT|STATIONERY|SPARE PARTS|ELECTRONICS|BAKERY|FUEL STATION|PLC|IMPORT EXPORT|BUTCHERY|PRINTING PRESS|HARDWARE STORE|GARAGE|CLINIC|BOUTIQUE|FURNITURE".split(
    "|"
)
GOODS = "BREAD|MILK 1L|SUGAR 1KG|COFFEE|MACCHIATO|WATER 2L|OIL 5L|PASTA|RICE 5KG|SOAP|PAPER A4|PEN|TONER|CEMENT|PAINT 4L|TYRE|BATTERY|OIL FILTER|LUNCH|SOFT DRINK|INJERA|SHIRT|LAMP|CABLE 2.5MM|PARACETAMOL|SYRUP|FLOUR|EGGS|TEA|BINDING".split(
    "|"
)
MONEY = "SUBTOTAL|TOTAL|CASH|TAX 1(15.00%)|TAXABLE 1|TXBL1|NOTAX|CHANGE|VAT 15%|TOTAL TAX|DISCOUNT|SERVICE 10%|CREDIT|CHEQUE|TURNOVER TAX 2%|TOT 2.00%|GROSS|NET|PAID|DEPOSIT|ROUND".split(
    "|"
)
SHORT = "CASH RECEIPT|THANK YOU|COPY|DUPLICATE|FISCAL RECEIPT|CASH SALES|REFUND|WELCOME|ERCA|NOT FISCAL|CASH INVOICE|SALES ATTACHMENT|PLEASE COME AGAIN|TABLE|OPERATOR|CASHIER|INVOICE|REPRINT".split(
    "|"
)
# (Amharic, English, what stands beside it): n a number, m money, d a date, w words, c a firm, p a person, i goods, q a small number, - nothing
BOOK = [
    x.split("/")
    for x in """ቀን/Date/d|ከ/From/c|ለ/To/c|አድራሻ/Address/a|ክ-ከተማ/S.C/a|ቀበሌ/Kebele/q|ወረዳ/Woreda/q|የቤት ቁጥር/H.No./q|የግብር ከፋይ መለያ ቁጥር/TIN No./n|የገዢ መለያ ቁጥር/Buyer's TIN/n|የተ.እ.ታ ቁጥር/VAT Reg. No./n|የተመዘገበበት ቀን/Date of Registration/d|የደረሰኝ ቁጥር/Receipt No./n|
የፊስካል ደረሰኝ ቁጥር/FS No./n|ተ.ቁ/No/q|የዕቃው ዓይነት/Description/i|የአገልግሎቱ ዓይነት/Type of Service/i|መለኪያ/Unit/-|ብዛት/Qty./q|የአንዱ ዋጋ/Unit Price/m|ጠቅላላ ዋጋ/Total Price/m|ድምር/Total/m|ንዑስ ድምር/Sub Total/m|ተ.እ.ታ (15%)/VAT (15%)/m|ተ.እ.ታ ጨምሮ/Total Incl. VAT/m|ጠቅላላ ድምር/Grand Total/m|
ቅድሚያ ክፍያ/Advance/m|ቀሪ/Balance/m|የገንዘቡ መጠን በፊደል/Amount in Words/w|ብር በፊደል/Birr in Words/w|የክፍያ ሁኔታ/Mode of Payment/-|በጥሬ ገንዘብ/Cash/-|በቼክ/By Cheque/n|የቼክ ቁጥር/Cheque No./n|በዱቤ/Credit/-|ባንክ/Bank/-|ምክንያት/Reason/i|ያዘጋጀው/Prepared by/p|የተቀበለው/Received by/p|ያጸደቀው/Approved by/p|
የገንዘብ ያዥ ፊርማ/Cashier's Signature/-|የሻጭ ፊርማ/Seller's Signature/-|የገዢ ስም/Buyer's Name/c|የደንበኛው ስም/Customer's Name/p|ስልክ/Tel./n|የሽያጭ ደረሰኝ/Sales Receipt/-|የገንዘብ መቀበያ ደረሰኝ/Cash Receipt Voucher/-|የእጅ በእጅ ሽያጭ ደረሰኝ/Cash Sales Invoice/-|ዋና ቅጂ ለገዢ/Original for Buyer/-|ሁለተኛ ቅጂ ለሒሳብ ክፍል/2nd Copy for Finance/-|
ሦስተኛ ቅጂ ለጥራዝ/3rd Copy for Pad/-|ያለ ፊስካል ደረሰኝ ዋጋ የለውም/Not valid without fiscal receipt/-|የሰሌዳ ቁጥር/Plate No./n|የትእዛዝ ቁጥር/Order No./n|ዊዝሆልዲንግ 2%/Withholding 2%/m|ቅናሽ/Discount/m""".replace(
        "\n", ""
    ).split("|")
]
CARD = [
    x.split("/")
    for x in """ሙሉ ስም/Full Name|ስም/Name|የአባት ስም/Father's Name|የአያት ስም/Grandfather's Name|የትውልድ ቀን/Date of Birth|የትውልድ ቦታ/Place of Birth|ፆታ/Sex|ጾታ/Sex|የሚያበቃበት ቀን/Date of Expiry|የተሰጠበት ቀን/Date of Issue|ዜግነት/Nationality|አድራሻ/Address|ስልክ/Phone Number|ክልል/Region|ዞን/Zone|ወረዳ/Woreda|ቀበሌ/Kebele|
ካርድ ቁጥር/Card No.|የመታወቂያ ቁጥር/ID No.|የፈቃድ ቁጥር/Licence No.|የፈቃድ ደረጃ/Category|የደም ዓይነት/Blood Group|የሥራ ድርሻ/Position|የሠራተኛ ቁጥር/Employee No.|የተማሪ ቁጥር/Student ID|ክፍል/Department|የሚያገለግልበት ጊዜ/Valid Until|የአደጋ ጊዜ ተጠሪ/Emergency Contact|ፊርማ/Signature|ልዩ ቁጥር/Unique No.|ሙያ/Occupation|የቤት ቁጥር/House No.""".replace(
        "\n", ""
    ).split("|")
]
PAIRS = [
    x.split("/")
    for x in "ወንድ/Male|ሴት/Female|ኢትዮጵያዊ/Ethiopian|ኢትዮጵያ/Ethiopia|አዲስ አበባ/Addis Ababa|ኦሮሚያ/Oromia|አማራ/Amhara|ትግራይ/Tigray|ሲዳማ/Sidama|አፋር/Afar|ሶማሌ/Somali|ሐረሪ/Harari|ድሬዳዋ/Dire Dawa|ጋምቤላ/Gambella|ቦሌ/Bole|አራዳ/Arada|ቂርቆስ/Kirkos|ልደታ/Lideta|ጉለሌ/Gulele|አውቶሞቢል/Automobile|መምህር/Teacher|ተማሪ/Student|ሐኪም/Doctor|ሹፌር/Driver|ነርስ/Nurse|ሒሳብ ሠራተኛ/Accountant".split(
        "|"
    )
]
TITLES = (
    "የመንጃ ፈቃድ|የነዋሪነት መታወቂያ ካርድ|የሠራተኛ መታወቂያ|የተማሪ መታወቂያ ካርድ|የንግድ ሥራ ፈቃድ|የሙያ ፈቃድ|Driving Licence|Resident ID Card|Employee ID Card|Student ID Card|Professional Licence|Identity Card|Federal Democratic Republic of Ethiopia".split(
        "|"
    )
    + OFFICES
)
FOOT = "ይህ ካርድ ጠፍቶ ያገኘ ሰው ለመሥሪያ ቤቱ ይመልስ።|ካርዱን ለሌላ ሰው ማስተላለፍ ክልክል ነው።|በሥራ ላይ እያሉ ካርዱን ይያዙ።|If found, please return this card to the office.|This card is not transferable.|The holder must carry this card at all times.|ለበለጠ መረጃ በ{n} ይደውሉ።|For more information call {n}.".split(
    "|"
)
FIRM = "ንግድ|ጠቅላላ ንግድ|ትሬዲንግ|ኮንስትራክሽን|ኢንጂነሪንግ|ቴክኖሎጂ|ትራንስፖርት|ሆቴል|አስመጪና ላኪ|የህትመት ሥራ|ፋርማሲ|ጋራዥ|የጽሕፈት መሣሪያ|ኤሌክትሮኒክስ|ምግብ ማቀነባበሪያ".split(
    "|"
)
FORM = "ኃ/የተ/የግ/ማ|ኃ/የተ/የግ/ማኅበር|አ/ማ|የኅ/ሥ/ማ|የግ/ድ".split("|")
ITEMS = "ወረቀት|እስክርቢቶ|ማኅተም|ቀለም|ኅትመት|ሲሚንቶ|ብረት|ጎማ|ዘይት|ጥገና|የእጅ ዋጋ|ምግብ|ውሃ|ነዳጅ|ባትሪ|ገመድ|አምፖል|ሳሙና|ስኳር|ዱቄት|ወንበር|ጠረጴዛ|መጽሐፍ|ፎቶ ኮፒ|ትራንስፖርት|ኪራይ|ቡና|ሻይ|መድኃኒት|ሚስማር|ቆርቆሮ|እንጨት|ባነር|ካርቶን|ቦርሳ|ጫማ".split(
    "|"
)
MON = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def part(v, held, k=7):
    """A list's share for training or for the test: a word is always on the same side."""
    w = [x for x in v if (zlib.crc32(str(x).encode()) % k == 0) == held]
    return w or list(v)


def ends(a):
    x = np.flatnonzero(a.max(0) > 0.3)
    return (int(x[0]), int(x[-1]) + 1) if len(x) else None


def tall(a):
    """On the canvas with room below."""
    return np.pad(a, ((0, TALL - a.shape[0]), (0, 0)))


class Slips:
    KINDS = {"till": 0.4, "book": 0.38, "card": 0.22}

    def __init__(self, g, held=False):
        self.g, self.r, self.rng, self.T, self.F, self.held, self.kind = g, g.r, g.rng, g.T, g.F, held, None
        self.why = {}
        have = lambda v: [p for p in v if os.path.exists(p)]
        self.mono, self.sans, self.serif = (
            have(v) for v in ((MONO_HELD, SANS_HELD, SERIF_HELD) if held else (MONO, SANS, SERIF))
        )
        back = [p for p in self.F.whole if any(k in os.path.basename(p) for k in ETH_HELD)]
        self.eth = (
            back if held else [p for p in self.F.whole if p not in back and not os.path.basename(p).startswith(SHOW)]
        )
        z = np.load(f"{DATA}/digits.npz")
        buf, self.digits = z["buf"], {}
        for c, o, (w, h), b in zip(z["ch"], z["off"], z["wh"], z["held"]):
            if bool(b) == held:
                self.digits.setdefault(chr(c), []).append(buf[o : o + w * h].reshape(h, w))
        self.room = {
            p: 0 if self.broad(p) > 0.098 or any(k in p for k in TIGHT) else 1 if self.broad(p) > 0.072 else 3
            for p in self.eth
        }  # how much bolder a type may be drawn before its loops close
        self.names = part([(x["ethiopic"], x["latin_canonical"]) for x in self.T._csv("given-names.csv")], held)
        self.firm, self.items = part(FIRM, held, 5), part(ITEMS, held, 5)
        self.trade, self.goods = part(TRADE, held, 5), part(GOODS, held, 5)
        self.places = part(
            [
                (x["am_label"], x["en_label"])
                for x in self.T._csv("places.csv")
                if x["en_label"].isascii() and len(x["en_label"]) < 24 and len(x["am_label"]) < 24
            ],
            held,
        )
        self.people = part(self.g.W.people, held) if self.g.W else []
        # Gen.hand's own writers and handwriting types, shared out the same way
        self.L, self.FF = copy.copy(g.L), copy.copy(g.F)
        who = set(part(g.L.people, held))
        self.L.d = {c: q for c, q in ((c, [a for a in v if a[0] in who]) for c, v in g.L.d.items()) if q}
        self.L.people = sorted(who & set(g.L.people))
        self.L.pens = [b for v in self.L.d.values() for *_, b in v]
        self.FF.hand = [p for p in g.F.hand if any(k in p for k in HAND_HELD) == held] or g.F.hand
        self.FF.whole = [p for p in g.F.whole if (p in back) == held] or g.F.whole

    def hand(self, t):
        """Gen.hand, with this side's writers and types."""
        g = self.g
        own = g.L, g.F
        g.L, g.F = self.L, self.FF
        try:
            return g.hand(t)
        finally:
            g.L, g.F = own

    def broad(self, p):
        """A type's stroke, against the letter's height."""
        a = (
            np.concatenate(
                [
                    np.pad(self.F.glyph(p, c)[0], ((0, 200 - self.F.glyph(p, c)[0].shape[0]), (2, 2)))
                    for c in "መለሰበ"
                    if c in self.F.has[p]
                ]
                or [np.zeros((200, 4))],
                1,
            )
            > 0.5
        )
        return (
            2
            * a.sum()
            / max(1, cv2.morphologyEx(a.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).sum())
            * 2
            / EM
        )

    LETTER, FIDEL, FIGURE = (
        0.68,
        0.77,
        0.80,
    )  # the least a letter must still look like itself: Latin; Amharic print, whose letters differ by a small stroke; figures, which no word helps to guess, and Amharic by hand
    BLOT = (
        0.42,
        0.58,
        0.52,
    )  # how much of a loop may be filled in, over the line, over any letter of it, and over an Amharic one
    FAINT = 28 / 255  # the least the ink stands out from its paper: the faintest line of the real papers has 29
    WHOLE = 0.8, 0.62  # of every letter, and of every narrow piece such as a comma, so much is inside the picture
    ALSO = 0.6  # a line above or below that shows more than this of itself can be read, and the label does not name it

    def clear(self, x, frame, more, box, s, last):
        """Is every letter still there, in the picture as the reader gets it? gen.seen() asks it of a word's length, before the line is straightened; here
        one lost figure is a wrong amount, so each half line's height is asked by itself, against the ink before it faded or blurred (more[0]).
        last: the box after straightening, the same object as box where the line was left alone."""
        con = cv2.GaussianBlur(x, (0, 0), 1)
        if float(np.quantile(con, 0.97) - np.quantile(con, 0.3)) < self.FAINT:
            return self.no("faint")
        clean, other = more
        if last is not box:  # the undamaged page goes the way the picture went
            X, Y = LAST[0]
            z = tuple(max(1, round(v / s)) for v in X.shape[::-1])
            X, Y = (cv2.resize(m, z, interpolation=cv2.INTER_LINEAR) / s for m in (X, Y))
            clean, frame, other = (
                cv2.remap(np.ascontiguousarray(q), X, Y, cv2.INTER_LINEAR) for q in (clean, frame, other)
            )
            box = last
        H = x.shape[0]
        ink = clean > 0.4
        at = np.flatnonzero(ink.any(0))
        yy = np.arange(len(clean), dtype=np.float32)[:, None]
        if not len(at):
            return self.no("cut")
        # Every letter inside the picture, by the ink it had.
        x0, y0, x1, y1 = (v / s for v in box)
        h = y1 - y0
        X0, X1, Y0, Y1 = (int(round(v)) for v in (x0 - PAD_X * h, x1 + PAD_X * h, y0 - PAD_Y * h, y1 + PAD_Y * h))
        inside = np.zeros_like(clean)
        inside[max(0, Y0) : max(0, Y1), max(0, X0) : max(0, X1)] = 1
        held = (clean * inside).sum(0)
        full = clean.sum(0)
        for n, least in zip((int(CAP * 0.7), int(CAP * 0.3)), self.WHOLE):
            k = np.ones(n)
            a, b = np.convolve(held, k, "same"), np.convolve(full, k, "same")
            m = b > (0.2 * np.median(b[at]) if n > CAP * 0.5 else 40)
            if (a[m] < least * b[m]).any():
                return self.no("cut")
        # The photograph's own fineness: letters under so many of its pixels are gone, whatever the shape of the blur says.
        k = np.ones((1, EM), np.uint8)
        up = cv2.dilate(np.where(ink, len(clean) - yy, 0).max(0)[None].astype(np.float32), k)[0]
        down = cv2.dilate(np.where(ink, yy, 0).max(0)[None].astype(np.float32), k)[0]
        high = float(np.median((up + down - len(clean))[at])) * s
        if high < (17 if self.fidel and self.byhand else 13 if self.fidel else 11 if self.figures else 10) or high < (
            0.6 if self.kind == "till" else 0.48
        ) * (box[3] - box[1]):
            return self.no("small")  # or so bent that they are a third of the picture's height

        def cut(a):
            c = crop_line(
                (255 - a * 255).clip(0, 255).astype(np.uint8),
                [v / s for v in box],
                height=H,
                max_width=50 * H,
                dark=False,
            )
            return c if c.shape == x.shape else cv2.resize(c, x.shape[::-1])

        lo = lambda k: (lambda b: b - cv2.blur(b, (H, H)))(cv2.GaussianBlur(k, (0, 0), H / 32))
        f = lambda k: np.convolve(k.sum(0), np.ones(H // 2), "same")
        u, w = lo(x), lo(cut(clean))
        v = lo(
            cut(np.maximum(clean, np.minimum(frame, 1) * 0.5))
        )  # rules and cell walls belong there: they are no damage
        uv, uu, vv, ww = f(u * v), f(u * u), f(v * v), f(w * w)
        top = ww.max()
        m = ww > 0.15 * np.median(ww[ww > 0.05 * top]) if top > 0 else ww > 0
        if not m.any() or float((uv / (np.sqrt(np.maximum(uu * vv, 0)) + 1e-6))[m].min()) < (
            self.FIGURE if self.figures or self.fidel and self.byhand else self.FIDEL if self.fidel else self.LETTER
        ):
            return self.no("shape")
        # Loops and gaps filled with ink: a blot has a letter's outline and says nothing.
        c = cut(clean)
        body = c > 0.6
        bare = (c < 0.02).astype(np.float32)
        y = x - cv2.blur(x * bare, (3 * H | 1, 3 * H | 1)) / np.maximum(cv2.blur(bare, (3 * H | 1, 3 * H | 1)), 0.02)
        dark = max(0.02, float(y[body].mean())) if body.any() else 1.0  # y: ink above the paper round it
        hole = (
            (cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((H // 4, H // 4), np.uint8)) > 0)
            & (c < 0.4)
            & (cut(np.minimum(frame, 1)) < 0.35)
        )
        if hole.sum() > 12:
            more = (y / dark - c) * hole
            g = lambda k: np.convolve(k.sum(0), np.ones(H), "same")
            n = g(hole)
            q = n > 10  # darker than the letter's own loop should be
            if (
                more.sum() > self.BLOT[0] * hole.sum()
                or q.any()
                and float((g(more) / np.maximum(n, 1))[q].max()) > self.BLOT[2 if self.fidel else 1]
            ):
                return self.no("blot")
        # A point or a comma is a few dots of ink and decides an amount: each must stand out from what is round it, a rule too.
        N, lab, st, _ = cv2.connectedComponentsWithStats((c > 0.45).astype(np.uint8), connectivity=8)
        for i in range(1, N):
            X, Y, w_, h_, n = st[i]
            if h_ > 0.3 * H or w_ > 0.3 * H or n < 2:
                continue
            a, b = max(0, Y - 2), max(0, X - 2)
            own = lab[a : Y + h_ + 2, b : X + w_ + 2] == i
            near = x[a : Y + h_ + 2, b : X + w_ + 2]
            ring = (cv2.dilate(own.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (
                c[a : Y + h_ + 2, b : X + w_ + 2] < 0.15
            )
            if ring.sum() > 3 and float(near[own].mean() - near[ring].mean()) < 0.3 * dark:
                return self.no("mark")
        # Faded to nothing beside its neighbours: the shape may be right and still too weak to see.
        e = f(u * w) / (ww + 1e-6)
        e = e[m]
        if e.min() < 0.22 * np.median(e):
            return self.no("faded")
        # Has another line come in? One that can be read whole, or on a slip one that has slid into a gap, would be read as part of this one.
        n = ink.sum(0)
        mid = np.interp(np.arange(clean.shape[1]), at, ((ink * yy).sum(0)[at] / n[at]))
        up = yy < mid[None]
        for side, much in zip((up, ~up), self.beside):
            if much > 150 and float((other * inside * side).sum()) > self.ALSO * much:
                return self.no("other")
        if self.kind != "till":
            return self.no(None)
        band = np.abs(yy - mid[None]) < CAP * 0.42
        band[:, : at[0]] = band[:, at[-1] :] = False
        return self.no(None if float(((frame > 0.4) & band).sum()) < 25 else "gap")

    def no(self, why):
        """Counts why lines were refused; true where there is no reason."""
        self.why[why] = self.why.get(why, 0) + 1
        return why is None

    def nudge(self, b, box, s):
        """The line finder's box on a leaning slip or card sits a quarter of a line too high or too low as often as not (measured on real ones): the
        next line shows, and the letters' tops or feet run out of the picture. By no more than leaves each letter, and surely each figure, itself."""
        r = self.r
        y0, y1 = box[1] * s, box[3] * s
        h = y1 - y0
        if r.random() < 0.5:
            d = r.gauss(0, 0.17) * h
            b = [b[0], b[1] + d, b[2], b[3] + d]
        most = (
            0.2 if self.few else 0.23 if self.figures or self.fidel else 0.3
        ) * h  # the crop reaches .2 beyond the box
        return [b[0], min(b[1], y0 + most), b[2], max(b[3], y1 - most)]

    # ---- what they say
    def dig(self, n):
        """n figures; in half of them noughts and eights, the two a slashed nought is taken for, come more often."""
        return "".join(
            self.r.choices("0123456789", [4, 1, 1, 1, 1, 1, 2, 1, 3, 1] if self.r.random() < 0.5 else [1] * 10, k=n)
        )

    def cash(self):
        """(birr, cents)"""
        r = self.r
        n = int(10 ** r.uniform(0.8, 5.6))
        if r.random() < 0.35:
            n = max(1, round(n, -r.choice([1, 2, 3])))
        return n, r.choice(["00", "00", "50", self.dig(2), self.dig(2), self.dig(2)])

    def amount(self, comma=None):
        n, c = self.cash()
        return (f"{n:,}" if (self.r.random() < 0.75 if comma is None else comma) else str(n)) + "." + c

    def date(self):
        r = self.r
        d, m, y = r.randint(1, 30), r.randint(1, 12), r.randint(2008, 2030)
        s = r.choice("///////-.")
        return r.choice(
            [
                f"{d:02}{s}{m:02}{s}{y}",
                f"{d:02}{s}{m:02}{s}{y % 100:02}",
                f"{d}{s}{m}{s}{y}",
                f"{d}{s}{m}{s}{y % 100:02}",
            ]
        )

    def person(self, k=0, n=None):
        return " ".join(v[k] for v in self.r.choices(self.names, k=n or self.r.choice([2, 3, 3])))

    def company(self):
        r = self.r
        a = r.choice(self.names)[0] if r.random() < 0.6 else r.choice(self.places)[0]
        return f"{a} {r.choice(self.firm)}" + (r.choice([" ", " ", "/"]) + r.choice(FORM) if r.random() < 0.75 else "")

    def number(self):
        r = self.r
        return r.choice(
            [
                lambda: "00" + self.dig(8),
                lambda: self.dig(10),
                lambda: r.choice(["09", "07"]) + self.dig(8),
                lambda: "0000" + self.dig(4),
                lambda: self.dig(r.randint(3, 8)),
                lambda: self.dig(13),
            ]
        )()

    def till_text(self):
        """A line of a slip, its words set where the machine sets them: a row of 24 to 42 places."""
        r, k, d = self.r, self.r.random(), self.dig
        W = r.choice([24, 28, 32, 32, 36, 40, 42])
        star = lambda: r.choice(["*", "*", "*", "", "", "Br ", "ETB "]) + self.amount()
        two = lambda a, b: a + " " * max(2, W - len(a) - len(b)) + b
        if k < 0.22:
            return two(r.choice(MONEY), star())
        if k < 0.29:
            return two(r.choice(self.goods), star())
        if k < 0.34:
            n = r.randint(1, 24)
            return two(f"{n} x {self.amount()}", star())
        if k < 0.50:
            return star()
        if k < 0.56:
            return r.choice(
                [
                    f"TIN: {self.number()}",
                    f"TIN:00{d(8)}",
                    f"TIN {d(10)}",
                    two("BUYER'S TIN", d(10)),
                    f"BUYER TIN: {d(10)}",
                ]
            )
        if k < 0.62:
            return r.choice([f"FS No.{d(8)}", f"FS No. 0000{d(4)}", f"FS NO:{d(8)}", f"INV No.{d(6)}", f"Ref: {d(9)}"])
        if k < 0.69:
            return r.choice(
                [d(10), "09" + d(8), "00" + d(8), "0000" + d(4), f"TEL 011{d(7)}", f"TEL:09{d(8)}", f"Mob. 09{d(8)}"]
            )
        if k < 0.78:
            t = f"{r.randint(0, 23):02}:{r.randint(0, 59):02}"
            t += r.choice(["", "", f":{r.randint(0, 59):02}"])
            return r.choice([self.date(), t, two(self.date(), t), f"{self.date()} {t}"])
        if k < 0.83:
            return self.person(1).upper()
        if k < 0.87:
            return f"{self.person(1, r.choice([1, 2]))} {r.choice(self.trade)}".upper()
        if k < 0.92:
            s = r.choice(part(SUB, self.held, 4))
            return r.choice(
                [
                    f"A/A S/CITY {s} W.{r.randint(1, 15):02}",
                    f"S/C {s} W. {r.randint(1, 15):02}",
                    f"H.NO {d(3)}/{r.choice('ABCDK')} {r.choice(self.places)[1].upper()}",
                    f"H.No {d(4)}",
                    f"{s}, ADDIS ABABA",
                    f"KEBELE {r.randint(1, 24):02}/{r.randint(1, 24):02} H.NO {d(3)}",
                ]
            )
        if k < 0.94:
            return r.choice(
                [
                    two("ITEM#", str(r.randint(1, 40))),
                    f"#{d(4)}",
                    two(f"#{d(6)}", r.choice("ABC")),
                    f"OPERATOR {r.randint(1, 9)}",
                    f"TABLE No {r.randint(1, 60)}",
                ]
            )
        if k < 0.96:
            return "".join(r.choices("ABCDEFGHJKLMN", k=3)) + "00" + d(5)
        if k < 0.985:
            return r.choice(SHORT)
        return r.choice(["- ", "-", "= "]) * r.randint(6, 16)

    # ---- the till's printer
    def dots(self, t, p, S, nought, wide):
        """The line as the machine's own dots: every letter in a cell of the same width."""
        f = self.F.font(p, S)
        adv = f.getlength("0")
        w = max(4, int(round(adv)))
        H = int(S * 1.5)
        y = int(S * 1.05)
        im = Image.new("L", (w * (len(t) + 1) + 4, H))
        d = ImageDraw.Draw(im)
        for i, c in enumerate(t):
            if c != " ":
                d.text((2 + i * w, y), c, 255, font=f, anchor="ls")
        a = np.array(im)
        a = (a > 110).astype(np.uint8)
        if nought != "own":
            cap = int(S * 0.72)
            q = max(1, S // 14)
            for i, c in enumerate(t):
                if c != "0":
                    continue
                x = 2 + i * w
                g = a[y - cap - 1 : y + 1, x : x + w]
                ys, xs = np.nonzero(g)
                if not len(xs):
                    continue
                x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                g = np.ascontiguousarray(g)
                if x1 - x0 < 5:
                    continue
                cv2.rectangle(
                    g,
                    (int(cx - (x1 - x0) * 0.18), int(cy - (y1 - y0) * 0.25)),
                    (int(np.ceil(cx + (x1 - x0) * 0.18)), int(cy + (y1 - y0) * 0.25)),
                    0,
                    -1,
                )  # the font's own mark, if any, out
                if nought == "dot":
                    cv2.rectangle(g, (int(cx - q / 2), int(cy - q)), (int(cx + q / 2), int(cy + q)), 1, -1)
                elif nought == "slash":
                    cv2.line(
                        g, (int(x0 + q), int(y1 - (y1 - y0) * 0.2)), (int(x1 - q), int(y0 + (y1 - y0) * 0.2)), 1, q
                    )
                a[y - cap - 1 : y + 1, x : x + w] = g
        return a, y, w

    def till(self):
        r, rng = self.r, self.rng
        p = r.choice(self.mono)
        pin = r.random() < 0.22
        S = r.choice([14, 16, 18]) if pin else r.choice([20, 22, 24, 24, 26, 30])  # the letter's dots
        nought = r.choices(["own", "slash", "dot", "plain"], [4, 5, 2, 1])[0]
        k = CAP / (S * 0.72)
        wide = r.uniform(0.58, 0.95)
        pitch = r.uniform(1.22, 1.75) * CAP
        t = self.till_text().strip()
        above, below = (self.till_text() for _ in "ab")
        a, f = [None] * 2
        thick = r.random() < 0.3 and not pin
        out = []
        left = r.randint(0, 6)
        for s, dy in ((t, 0), (above, -pitch), (below, pitch)):
            if dy:
                s = s[: len(t) + 6]
                s = " " * r.randint(0, max(0, len(t) - len(s))) + s
            m, y, w = self.dots(s, p, S, nought, wide)
            if thick:
                m = cv2.dilate(m, np.ones((1, 2), np.uint8))
            out.append((m, y, dy, 0 if not dy else r.randint(-left, left) * w))
        W = max(out[0][0].shape[1] + 12, 24)
        X = int(W * k * wide) + EM
        a, f = np.zeros((TALL, X), np.float32), np.zeros((TALL, X), np.float32)
        n = max(3, int(round(k)))
        for m, y, dy, dx in out:
            if pin:
                c = np.zeros((n, n), np.float32)
                cv2.circle(c, (n // 2, n // 2), max(1, n // 2), 1, -1)
                q = np.kron(m.astype(np.float32), c)
                q = cv2.resize(q, (int(m.shape[1] * k * wide), int(m.shape[0] * k)), interpolation=cv2.INTER_AREA)
            else:
                q = cv2.resize(
                    m.astype(np.float32),
                    (int(m.shape[1] * k * wide), int(m.shape[0] * k)),
                    interpolation=cv2.INTER_LINEAR,
                )
                q = np.clip((cv2.GaussianBlur(q, (0, 0), k * 0.35) - 0.3) * 2.5, 0, 1)
            to = f if dy else a
            top, x = int(BASE + dy - y * k), int(EM * 0.4 + dx * k * wide)
            u0, u1, x0, x1 = max(0, top), min(TALL, top + q.shape[0]), max(0, x), min(X, x + q.shape[1])
            if u1 > u0 and x1 > x0:
                to[u0:u1, x0:x1] = np.maximum(to[u0:u1, x0:x1], q[u0 - top : u1 - top, x0 - x : x1 - x])
        whole = a.copy()
        self.more = [whole, f.copy()]
        h = r.random()  # the heat: even, weak on one side, tired in places, dead points of the head
        if h < 0.3:
            v = 1 - r.uniform(0.15, 0.55) * np.clip(
                np.linspace(-0.3, 1, X) if r.random() < 0.5 else np.linspace(1, -0.3, X), 0, 1
            )
            a = a * v[None]
            f = f * v[None]
        elif h < 0.5:
            v = np.clip(1 - np.abs(smooth_noise(X, 60, rng, 0.22)), 0.4, 1)
            a = a * v[None]
            f = f * v[None]
        if r.random() < 0.12:
            for _ in range(r.randint(1, 3)):
                x = r.randrange(X)
                a[:, x : x + max(1, int(k * wide))] = f[:, x : x + max(1, int(k * wide))] = 0
        if r.random() < 0.15:
            a = a * r.uniform(0.5, 0.8)
        self.g.frame, self.g.src = f * r.uniform(0.9, 1.4), self.g.DOTS
        return a, " ".join(t.split()), False

    # ---- typesetting
    def type_line(self, t, lat, r, bold=0, sp=1.0, track=0, eth=None, size=EM):
        """(ink on the tall canvas, left end of the letters) in one Ethiopic and one Latin type."""
        need = {c for c in t if not c.isascii()}
        pool = [p for p in (eth or self.eth) if need <= self.F.has[p]]
        if not pool:
            return None
        pe = r.choice(pool)
        fe, fl = self.F.font(pe, size), self.F.font(lat, size)
        parts = [(c, fl if c.isascii() else fe) for c in t]
        W = int(sum(f.getlength(c) + track for c, f in parts) * max(1, sp) + EM * 2)
        im = Image.new("L", (W, TALL))
        d = ImageDraw.Draw(im)
        x = EM * 0.4
        run = ""

        def put(s, f):
            nonlocal x
            d.text(
                (x, BASE), s, 255, font=f, anchor="ls", stroke_width=min(bold, self.room.get(pe, 1)) if f is fe else 0
            )
            x += f.getlength(s)

        for i, (c, f) in enumerate(parts):
            if c == " " or track:
                if run:
                    put(run, parts[i - 1][1])
                    run = ""
                if c == " ":
                    x += f.getlength(" ") * sp + track
                else:
                    put(c, f)
                    x += track
                continue
            if run and parts[i - 1][1] is not f:
                put(run, parts[i - 1][1])
                run = ""
            run += c
        if run:
            put(run, parts[-1][1])
        return np.asarray(im, np.float32)[:, : int(min(W, x + EM * 0.4))] / 255

    # ---- the pen
    def pen(self, t):
        """Figures and the marks between them in one hand: real figures (slips_digits.npz), marks drawn with a pen as broad."""
        r, rng = self.r, self.rng
        H = r.uniform(0.62, 0.86) * EM
        sl, sx, gap = r.gauss(0.05, 0.12), r.uniform(0.78, 1.15), r.uniform(-1, 11)
        w = r.uniform(2.2, 6.2)
        mine = {
            c: r.sample(self.digits[c], min(len(self.digits[c]), r.choice([1, 2, 2])))
            for c in sorted(set(t))
            if c in self.digits
        }
        up, tilt = r.uniform(0.5, 2.6), r.gauss(0, 0.02)
        cv, x = np.zeros((EM * 3, int(len(t) * EM + 2 * EM)), np.uint8), EM * 0.5
        steep = r.uniform(0.2, 0.6)
        for c in t:
            y = BASE + tilt * (x - EM) + r.gauss(0, up)
            if c in mine:
                m = r.choice(mine[c])
                h = H * r.uniform(0.9, 1.1)
                s = h / m.shape[0]
                ww = min(m.shape[1] * s * sx * r.uniform(0.93, 1.07), h * 0.98)
                if c != "1":
                    ww = max(ww, h * 0.38)
                q = (
                    cv2.resize(
                        m, (max(3, int(ww)), max(6, int(h))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
                    ).astype(np.float32)
                    / 255
                )
                p = int(abs(sl) * h) + 5
                q = np.pad(q, ((5, 5), (p, p)))
                b = float(
                    (q > 0.5).sum()
                    / max(1.0, cv2.Canny((q > 0.5).astype(np.uint8) * 255, 50, 150).astype(bool).sum() / 2)
                )
                z = w - b  # its own breadth, brought to this pen's
                if z > 1.4:
                    q = cv2.dilate(
                        q, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)) if z < 3 else np.ones((3, 3), np.uint8)
                    )
                elif z < -1.8 and b > 4:
                    q = cv2.erode(q, np.ones((2, 2), np.uint8))
                q = cv2.warpAffine(q, np.float32([[1, -sl, sl * q.shape[0] / 2], [0, 1, 0]]), q.shape[::-1])
                q = elastic(q, rng, r.uniform(0.3, 1.6), r.uniform(12, 24))
                X, Y = int(x) - p, int(y) - q.shape[0] + 5
                adv = ww
                Y0, X0 = max(0, Y), max(0, X)
                g = cv[Y0 : Y + q.shape[0], X0 : X + q.shape[1]]
                q = q[Y0 - Y : Y0 - Y + g.shape[0], X0 - X : X0 - X + g.shape[1]]
                np.maximum(g, (np.clip(q, 0, 1) * 255).astype(np.uint8), out=g)
            else:
                line = lambda *pts: cv2.polylines(
                    cv,
                    [np.round((np.array(pts, np.float32) + rng.normal(0, 0.8, (len(pts), 2))) * 16).astype(np.int32)],
                    False,
                    255,
                    max(1, int(round(w))),
                    cv2.LINE_AA,
                    4,
                )
                adv = {" ": EM * 0.5, "/": H * steep + 4, "-": H * 0.4, "=": H * 0.5}.get(c, H * 0.14)
                if c in ".,":
                    x += r.uniform(1, 7)
                    adv += r.uniform(2, 9)
                if c == "/":
                    o = H * r.uniform(0.12, 0.35)
                    line((x, y + o), (x + H * steep, y - H - o))
                elif c == "-":
                    line((x, y - H * 0.45), (x + H * 0.36, y - H * 0.45 + r.gauss(0, 2)))
                elif c == "=":
                    line((x, y - H * 0.55), (x + H * 0.45, y - H * 0.55))
                    line((x, y - H * 0.32), (x + H * 0.45, y - H * 0.3))
                elif c == ".":
                    cv2.circle(cv, (int(x + 3), int(y - 2)), max(3, int(w * r.uniform(0.65, 1))), 255, -1, cv2.LINE_AA)
                elif c == ",":
                    line((x + 5, y - 4), (x + 4, y + 2), (x, y + H * 0.2))
                elif c != " ":
                    return None
            x += adv + gap + r.gauss(0, 1.2)
        return cv[:, : int(x + EM * 0.4)].astype(np.float32) / 255

    def written(self, what):
        """(ink, text) of an answer written by hand."""
        r = self.r
        if what in "nmdq":
            if what == "m":
                n, c = self.cash()
                t = r.choice([f"{n:,}.{c}", f"{n}.{c}", f"{n}/{c}", f"{n}", f"{n}=", f"{n:,}"])
            else:
                t = {
                    "n": self.number,
                    "d": self.date,
                    "q": lambda: r.choice([str(r.randint(1, 60)), f"{r.randint(1, 24):02}", self.dig(3)]),
                }[what]()
            return self.pen(t), t
        if what == "i" and self.people and r.random() < 0.5:
            a, t = self.g.W.answer(r.choice(self.people), r)
            return a, t
        t = {
            "w": lambda: words(self.cash()[0]) + r.choice([" ብር", " ብር ብቻ", " ብር ብቻ", ""]),
            "c": self.company,
            "p": self.person,
            "a": lambda: r.choice(self.places)[0],
            "i": lambda: " ".join(r.sample(self.items, r.choice([1, 1, 2]))),
        }[what]()
        return self.hand(self.T.clean(t)), self.T.clean(t)

    def book(self):
        r, k = self.r, self.r.random()
        am, en, what = r.choice(BOOK)
        lat = r.choice(self.serif if r.random() < 0.7 else self.sans)
        bold, track = r.choice([0, 0, 1, 1, 2]), r.choice([0, 0, 0, 0, 0, 6, 14])
        small, thick = r.uniform(0.6, 0.95), r.choice([1, 2, 2, 3, 4, 5])
        row, said, inked = [], [], False  # row: (ink, frame)
        g = lambda lo, hi: np.zeros((TALL, r.randint(lo, hi)), np.float32)
        fin = lambda a: (lambda e: a[:, e[0] : e[1]] if e else None)(ends(a))
        top, foot = (
            BASE - int(CAP * r.uniform(1.35, 2.2)),
            BASE + int(CAP * r.uniform(0.05, 0.7)),
        )  # a cell's walls run past the letters, up and down

        def wall():
            f = np.zeros((TALL, thick + 2), np.float32)
            f[(0 if r.random() < 0.5 else max(0, top)) : (TALL if r.random() < 0.5 else foot), 1 : 1 + thick] = 1
            return np.zeros_like(f), f

        def label(s, near=None):
            a = self.type_line(self.T.clean(s), lat, r, bold, r.uniform(0.9, 1.6), track)
            if a is None or fin(a) is None:
                return None
            a = fin(a)
            f = np.zeros_like(a)
            if near:  # the other language's line, over it or under it
                b = self.type_line(self.T.clean(near), lat, r, bold, 1.0, 0)
                if b is not None and fin(b) is not None:
                    b = fin(b)
                    d = int(CAP * r.uniform(1.25, 1.7)) * r.choice([-1, 1])
                    b = np.roll(b, d, 0)
                    b[: max(0, d)] = 0
                    if d < 0:
                        b[d:] = 0
                    o = r.randint(0, max(0, a.shape[1] - b.shape[1]))
                    n = min(b.shape[1], a.shape[1] - o)
                    f[:, o : o + n] = b[:, :n] * 1.2
            if small < 0.93:
                v = [
                    cv2.warpAffine(
                        q,
                        np.float32([[small, 0, 0], [0, small, BASE * (1 - small)]]),
                        (max(8, int(q.shape[1] * small)), TALL),
                        flags=cv2.INTER_AREA,
                    )
                    for q in (a, f)
                ]
                a, f = v
            return a, f, f  # printed words that are no part of the text

        def answer(w):
            a, t = self.written(w)
            if a is None:
                return None
            a = fin(tall(a) * r.uniform(0.78, 1))
            if a is None or not t:
                return None
            return a, t

        def ruled(a, f=None, y=None, over=8):  # the printed line it is written on, or through
            f = np.zeros_like(a) if f is None else f
            y = BASE + int(EM * r.uniform(-0.1, 0.2)) if y is None else y
            if style == "line":
                cv2.line(f, (0, y), (f.shape[1], y), 1.0, thick)
            elif style == "dots":
                [cv2.circle(f, (q, y), r.choice([1, 2]), 1.0, -1) for q in range(2, f.shape[1], step)]
            return f

        under = lambda t: (
            BASE + int(EM * r.uniform(0.12, 0.24)) if "." in t or "," in t else None
        )  # through a figure, yes; through its point, no
        style, step = r.choices(["line", "dots", "none"], [6, 2, 2])[0], r.randint(7, 13)
        if k < 0.24:  # birr in one cell, cents in the next
            if r.random() < 0.4:
                am, en, _ = r.choice([x for x in BOOK if x[2] == "m"])
                q, o = r.choice([(am, en), (en, am), (en.upper(), am)])
                p = label(q, None if r.random() < 0.4 else o)
                if p is None:
                    return None
                row += [p, (g(6, 30),) * 2]
                said.append(self.T.clean(q))
            n, c = self.cash()
            one = r.random()
            cells = [f"{n:,}" if r.random() < 0.3 else str(n), c]
            y = BASE + int(CAP * r.uniform(0.17 if n > 999 else 0.02, 0.32))
            style = "line"
            if one < 0.3:
                cells = [r.choice(cells)]
            row.append(wall())
            for t in cells:
                a = self.pen(t)
                a = a if a is None else fin(tall(a))
                if a is None:
                    return None
                a = np.concatenate([g(2, 34), a * r.uniform(0.8, 1), g(1, 34)], 1)
                row.append((a, ruled(a, None, y)))
                row.append(wall())
                said.append(t)
            inked = True
        elif k < 0.55:  # question and answer
            while what == "-":
                am, en, what = r.choice(BOOK)
            q = r.choice([am, en, en, f"{am} / {en}"])
            p = label(q, None if "/" in q or r.random() < 0.35 else (en if q == am else am))
            h = answer(what)
            if p is None or h is None:
                return None
            a, t = h
            a = np.concatenate([g(4, 60), a, g(4, 120)], 1)
            row += [p, (a, ruled(a, None, under(t)))]
            said += [self.T.clean(q), t]
            inked = True
        elif k < 0.74:  # the answer alone, on its line or in its cell
            h = answer(r.choice("nnnddddmmcccwwwiipq"))
            if h is None:
                return None
            a, t = h
            a = np.concatenate([g(4, 40), a, g(4, 60)], 1)
            row.append((a, ruled(a, None, under(t))))
            said.append(t)
            inked = True
            if r.random() < 0.25:
                row = [wall(), *row, wall()]
        elif k < 0.95:  # the printed words alone
            q = r.choice([am, am, en])
            p = label(q, None if r.random() < 0.3 else (en if q == am else am))
            if p is None:
                return None
            row.append(p)
            said.append(self.T.clean(q))
            e = r.random()
            if e < 0.2:
                row = [wall(), (g(4, 40),) * 2, *row, (g(4, 40),) * 2, wall()]
            elif e < 0.45:
                a = g(60, 300)
                style = "line"
                row.append((a, ruled(a, None, BASE + 2)))  # a blank nobody filled in
            elif e < 0.55:
                a = np.zeros((TALL, 70), np.float32)
                f = a.copy()
                cv2.rectangle(f, (6, BASE - 46), (60, BASE + 6), 1.0, thick)
                row.append((a, f))  # a tick box
        else:  # the book's own number, off a numbering machine
            t = r.choice(["№ ", "№", "No. ", "No "]) + self.dig(r.randint(4, 7))
            pool = [p for p in self.serif + self.sans if "№" in self.has(p)]
            p = r.choice(pool or self.serif)
            if "№" in t and not pool:
                t = "No. " + t.split("№")[1].strip()
            im = Image.new("L", (EM * len(t), TALL))
            ImageDraw.Draw(im).text(
                (20, BASE), t, 255, font=self.F.font(p, EM), anchor="ls", stroke_width=r.choice([0, 1, 2])
            )
            a = fin(np.asarray(im, np.float32) / 255)
            row.append((a, np.zeros_like(a)))
            said.append(t)
        a, f, o = (
            np.pad(np.concatenate([v[i] if len(v) > i else np.zeros_like(v[0]) for v in row], 1), ((0, 0), (44, 44)))
            for i in range(3)
        )
        self.more = [a, o]
        self.g.frame, self.g.src = f, self.g.FORM_HAND if inked else self.g.FORM_PRINT
        return a, " ".join(said), inked

    def has(self, p):
        """The few signs beyond ASCII that a Latin type may lack."""
        k = "№"
        f = self.F.font(p, 40)
        draw = lambda c: bytes(f.getmask(c, "L"))
        return {k} if draw(k) != draw("\uffff") else set()

    # ---- cards
    def card(self):
        r, k = self.r, self.r.random()
        lat = r.choice(self.sans)
        bar = lambda: r.choice([" | ", " | ", "|", " |", "| "])
        pale, bold, code, near = False, r.choice([1, 2, 2, 3]), False, None
        if k < 0.5:
            am, en = r.choice(CARD)
            t = r.choice([f"{am}{bar()}{en}"] * 6 + [am, en])
            pale, bold = r.random() < 0.85, r.choice([0, 0, 0, 1])
        elif k < 0.66:
            v = r.choices(self.names, k=3)
            n = [" ".join(x[i] for x in v) for i in (0, 1)]
            i = r.randrange(2)
            t, near = n[i], n[1 - i]
        elif k < 0.77:  # one day in both calendars
            y, m, d = r.randint(1950, 2035), r.randint(1, 12), r.randint(1, 28)
            e = f"{y - 8 + (m > 8)}", f"{(m + 3) % 12 + 1:02}", f"{r.randint(1, 30):02}"
            s = r.choice("////-")
            g = f"{y}{s}{m:02}{s}{d:02}", f"{y}{s}{MON[m - 1]}{s}{d:02}", f"{d:02}{s}{m:02}{s}{y}"
            q = s.join(e[::-1]), s.join(e)
            t = r.choice(q) + bar() + r.choice(g) if r.random() < 0.8 else r.choice(q + g)
        elif k < 0.86:
            am, en = r.choice(PAIRS) if r.random() < 0.7 else r.choice(self.places)
            t = r.choice([f"{am}{bar()}{en}"] * 3 + [am, en])
        elif k < 0.93:
            t = r.choice(
                [
                    self.dig(16),
                    self.dig(12),
                    " ".join(self.dig(4) for _ in "abc"),
                    " ".join(self.dig(4) for _ in "abcd"),
                    "FIN " + " ".join(self.dig(4) for _ in "abc"),
                    "SN: " + self.dig(7),
                    "09" + self.dig(8),
                    "+2519" + self.dig(8),
                    f"{r.choice(['AA', 'OR', 'AM'])}{self.dig(6)}",
                ]
            )
            code = t.replace(" ", "").isdigit() and len(t) > 11 and r.random() < 0.75
        elif k < 0.97:
            t = r.choice(TITLES)
        else:
            t = r.choice(FOOT).replace("{n}", self.dig(4))
            bold = 0
        t = self.T.clean(t)
        a = self.type_line(t, lat, r, bold, r.uniform(0.8, 1.4), r.choice([0, 0, 0, 2, 5]))
        if a is None or ends(a) is None:
            return None
        a = np.pad(a, ((0, 0), (20, 40)))
        f = np.zeros_like(a)
        H, W = a.shape
        X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        if near:
            b = self.type_line(self.T.clean(near), lat, r, bold)
            if b is not None:
                d = int(CAP * r.uniform(1.5, 2.1)) * (1 if near.isascii() else -1)
                b = np.roll(b, d, 0)[:, :W]
                if d < 0:
                    b[d:] = 0
                else:
                    b[:d] = 0
                f[:, 20 : 20 + b.shape[1]] = b[:, : W - 20]
        self.more = [a, f.copy()]
        if r.random() < 0.8:  # the fine waves of the card's ground
            for _ in range(r.randint(1, 3)):
                u, A, s, w = r.uniform(0.004, 0.05), r.uniform(4, 26), r.uniform(5, 22), r.uniform(0.5, 2)
                z = Y * r.uniform(0.6, 1) + X * r.uniform(-0.5, 0.5) + A * np.sin(X * u + r.uniform(0, 6))
                f = np.maximum(
                    f,
                    cv2.GaussianBlur((np.abs(z % s - s / 2) < w).astype(np.float32), (0, 0), 0.8)
                    * r.uniform(0.04, 0.2),
                )
        if code:  # the number stands right on its bars
            x0, x1 = ends(a)
            q, x = np.zeros(W, np.float32), x0 + r.randint(-6, 6)
            while x < x1:
                b = r.choice([3, 3, 6, 9])
                q[max(0, x) : x + b] = 1
                x += b + r.choice([3, 3, 6, 9])
            f[BASE + r.randint(3, 12) :] = q * 1.3
        if r.random() < 0.9:
            s = r.uniform(2, 5.6 if t.isascii() else 5)
            a, f = cv2.GaussianBlur(a, (0, 0), s), cv2.GaussianBlur(f, (0, 0), s)  # a phone too near to plastic
        self.g.pale = r.uniform(38, 85) if pale else None
        self.g.frame, self.g.src = f, self.g.PRINT
        return a, t, False

    def line(self):
        """(ink, text, by hand), as Gen.line gives it; None where a type lacks a letter."""
        self.kind = self.r.choices(list(self.KINDS), list(self.KINDS.values()))[0]
        got = getattr(self, self.kind)()
        if got:
            self.beside = [
                float(q.sum()) for q in np.split(self.more[1], [BASE - CAP // 2])
            ]  # how much other text stands above, and below
        if self.kind == "till" or self.r.random() < 0.6:
            self.g.prev = np.zeros((EM * 3, 600), np.float32)  # it has its own lines above and below
        self.fidel, self.figures = (
            any(map(f, got[1])) if got else False for f in (lambda c: not c.isascii(), str.isdigit)
        )
        self.few, self.byhand = bool(got) and len(got[1]) < 4, bool(got) and got[2]
        return got
