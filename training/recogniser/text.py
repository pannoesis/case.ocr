"""What the synthetic lines say: news text, form fields, licences, letters, rare characters.

Every string uses only characters the recogniser can output, so a label is never lossy.
"""

import csv
import glob
import random
import re

from training.config import DATA, META, NAMES

MONTHS = "መስከረም ጥቅምት ኅዳር ህዳር ታኅሣሥ ታህሳስ ጥር የካቲት መጋቢት ሚያዝያ ግንቦት ሰኔ ሐምሌ ነሐሴ ጳጉሜን".split()
DAYS = "ሰኞ ማክሰኞ ረቡዕ ሐሙስ ዓርብ ቅዳሜ እሑድ".split()
LABELS = """ስም|ሙሉ ስም|የአባት ስም|የአያት ስም|የእናት ስም|ጾታ|ፆታ|ዕድሜ|እድሜ|የትውልድ ቀን|የትውልድ ቦታ|የትውልድ ዘመን|ዜግነት|ብሔር|ሃይማኖት|የጋብቻ ሁኔታ|ሥራ|የሥራ ዓይነት|የትምህርት ደረጃ|
አድራሻ|ክልል|ዞን|ወረዳ|ከተማ|ክፍለ ከተማ|ቀበሌ|የቤት ቁጥር|ስልክ ቁጥር|ስልክ|ኢሜይል|ፖ.ሣ.ቁ|የመታወቂያ ቁጥር|የግብር ከፋይ መለያ ቁጥር|የንግድ ፈቃድ ቁጥር|የንግድ ምዝገባ ቁጥር|
የመንጃ ፈቃድ ቁጥር|የመንጃ ፈቃድ ደረጃ|የተሰጠበት ቀን|የሚያበቃበት ቀን|የአገልግሎት ዘመን|የሰሌዳ ቁጥር|የሻንሲ ቁጥር|የሞተር ቁጥር|የተሽከርካሪው ዓይነት|ሞዴል|የተሠራበት ዘመን|ቀለም|የባለቤቱ ስም|የአሽከርካሪው ስም|
የፖሊሲ ቁጥር|የውል ቁጥር|የአደጋው ቀን|የአደጋው ቦታ|የአደጋው ሁኔታ|የጉዳት መጠን|የጥገና ዋጋ|የካሳ መጠን|የደንበኛው ስም|የተከፈለው መጠን|ጠቅላላ ድምር|ድምር|ቫት|የአንዱ ዋጋ|ብዛት|መለኪያ|የዕቃው ዓይነት|ተ.ቁ|ዝርዝር|ምርመራ|
ፊርማ|ቀን|ቁጥር|ማኅተም|ያዘጋጀው|ያረጋገጠው|ያጸደቀው|የተቀባይ ስም|የከፋይ ስም|የባንክ ሒሳብ ቁጥር|የሒሳብ ቁጥር|ቅርንጫፍ|በፊደል|በአሃዝ|ምክንያት|ማስታወሻ|ግልባጭ|ጉዳዩ|ለ|ከ|የማመልከቻ ቁጥር|የደረሰኝ ቁጥር|የመዝገብ ቁጥር|የፍርድ ቤት ስም|
የሕሙማን ስም|የካርድ ቁጥር|የምርመራ ውጤት|የሐኪሙ ስም|የታዘዘ መድኃኒት|የተማሪው ስም|ክፍል|የትምህርት ዓይነት|ውጤት|አማካይ|ደረጃ""".replace("\n", "").split("|")
VALUES = """ወንድ|ሴት|ያገባ|ያላገባ|ያገባች|ያላገባች|የተፋታ|ኢትዮጵያዊ|ኢትዮጵያዊት|አማራ|ኦሮሞ|ትግሬ|መምህር|ሐኪም|ነጋዴ|ገበሬ|ሹፌር|መሐንዲስ|የቤት እመቤት|ተማሪ|የመንግሥት ሠራተኛ|ሒሳብ ሠራተኛ|
ነጭ|ጥቁር|ቀይ|ሰማያዊ|ብር ቀለም|አረንጓዴ|ግራጫ|አዎ|የለም|አይደለም|የግል|የንግድ|የመንግሥት|አንደኛ ደረጃ|ሁለተኛ ደረጃ|ዲፕሎማ|ዲግሪ|ማስተርስ|ደረጃ 1|ደረጃ 2|ደረጃ 3|ሕዝብ 1|ሕዝብ 2|ደረቅ 1|ደረቅ 2|ፈሳሽ 1|
የፊት መብራት|የኋላ መብራት|የፊት መስታወት|የጎን መስታወት|የፊት መከላከያ|የኋላ መከላከያ|የሞተር ክዳን|የቀኝ በር|የግራ በር|ጎማ|ራዲያተር|ቀለም መቀባት|የእጅ ዋጋ|ቶዮታ|ኒሳን|ሱዙኪ|ሀዩንዳይ|አይሱዙ|ቪትዝ|ኮሮላ|ሚኒባስ|ሲኖትራክ|ባጃጅ|ሞተር ሳይክል""".replace(
    "\n", ""
).split("|")
OFFICES = """የኢትዮጵያ ፌዴራላዊ ዴሞክራሲያዊ ሪፐብሊክ|የአዲስ አበባ ከተማ አስተዳደር|የትራንስፖርት ሚኒስቴር|የገቢዎች ሚኒስቴር|የንግድና ቀጣናዊ ትስስር ሚኒስቴር|የአሽከርካሪ ብቃት ማረጋገጫ ፈቃድ|የንግድ ሥራ ፈቃድ|የነዋሪነት መታወቂያ ካርድ|
የልደት ምስክር ወረቀት|የጋብቻ ምስክር ወረቀት|የተሽከርካሪ ባለቤትነት ደብተር|የገንዘብ መቀበያ ደረሰኝ|የዕቃ መጠየቂያ ቅጽ|የክፍያ ማዘዣ|የአደጋ ማስታወቂያ ቅጽ|የካሳ ጥያቄ ቅጽ|የፌዴራል ፖሊስ ኮሚሽን|የፍትሕ ሚኒስቴር|የትምህርት ሚኒስቴር|የጤና ሚኒስቴር|
የውክልና ሥልጣን ማስረጃ|የሽያጭ ውል|የቤት ኪራይ ውል|የሥራ ልምድ ማስረጃ|የትምህርት ማስረጃ|የመኪና ኢንሹራንስ|የሦስተኛ ወገን የመድን ሽፋን""".replace("\n", "").split(
    "|"
)
LETTER = """ለሚመለከተው ሁሉ|ጉዳዩ፡- ስለ ዕረፍት ፈቃድ ጥያቄ|ከላይ በርዕሱ እንደተጠቀሰው|ከሰላምታ ጋር|አመልካች|በመሆኑም ተገቢው ትብብር እንዲደረግልኝ በአክብሮት እጠይቃለሁ።|ስለሆነም ይህንኑ አውቃችሁ አስፈላጊውን እንድታደርጉ እናሳስባለን።|
እኔ ስሜና አድራሻዬ ከላይ የተገለጸው ግለሰብ|ከዚህ በላይ የሰጠሁት መረጃ ትክክል መሆኑን በፊርማዬ አረጋግጣለሁ።|ተሽከርካሪው ከፊት ለፊት ተጋጭቶ ጉዳት ደርሶበታል።|በደረሰው አደጋ ምክንያት የካሳ ክፍያ እንዲፈጸምልኝ አመለክታለሁ።|ግልባጭ፡-|ማሳሰቢያ፡-""".replace(
    "\n", ""
).split("|")
ONES = " አንድ ሁለት ሦስት አራት አምስት ስድስት ሰባት ስምንት ዘጠኝ".split(" ")
TENS = " አሥር ሃያ ሠላሳ አርባ ሃምሳ ስልሳ ሰባ ሰማንያ ዘጠና".split(" ")
CARS = "TOYOTA COROLLA|TOYOTA VITZ|HILUX|LAND CRUISER|SUZUKI DZIRE|HYUNDAI ACCENT|ISUZU FSR|NISSAN|BAJAJ|SINOTRUK HOWO|LIFAN|BYD".split(
    "|"
)


def words(n):
    if n >= 1000:
        a, b = divmod(n, 1000)
        return (words(a) + " ሺህ " + words(b)).strip()
    if n >= 100:
        a, b = divmod(n, 100)
        return (ONES[a] + " መቶ " + words(b)).strip()
    if n < 10:
        return ONES[n]
    a, b = divmod(n, 10)
    return (("አሥራ" if a == 1 and b else TENS[a]) + " " + ONES[b]).strip()


def geez(n):
    """1..9999 in Ge'ez numerals."""
    u, t = " ፩፪፫፬፭፮፯፰፱", " ፲፳፴፵፶፷፸፹፺"
    two = lambda k: (t[k // 10] + u[k % 10]).replace(" ", "")
    a, b = divmod(n, 100)
    return (("" if a == 1 else two(a)) + "፻" if a else "") + two(b)


class Text:
    def __init__(self, chars, seed=0, sentences=None):
        """`sentences`: what to write instead of clean_text.py's choice."""
        self.r = random.Random(seed)
        self.ok = set(chars)
        self.eth = [c for c in chars if len(c) == 1 and 0x1200 <= ord(c) <= 0x135A]
        self.sent = self._corpus(sentences)
        self.words = [w for s in self.sent for w in s.split() if 1 < len(w) < 18] or VALUES
        self.names = [x["ethiopic"] for x in self._csv("given-names.csv")]
        self.places = [x["am_label"] for x in self._csv("places.csv")]
        self.people = [x["am_label"] for x in self._csv("people.csv")]
        self.latin = [x["latin_canonical"] for x in self._csv("given-names.csv")]
        # Words holding each uncommon letter, so rare letters also appear inside real words.
        count = {}
        for w in self.words:
            for c in set(w):
                count[c] = count.get(c, 0) + 1
        self.rare = {}
        for w in self.words:
            for c in set(w):
                if 0x1200 <= ord(c) <= 0x135A and count[c] < 400:
                    self.rare.setdefault(c, []).append(w)
        self.rare_keys = sorted(self.rare)
        if len(self.words) > 250000:
            self.words = self.r.sample(self.words, 250000)  # as varied, a fraction of the memory
        # Letters no handwritten training line has: real handwriting can never teach these, so the drawn lines must.
        self.unseen = sorted(set(self.eth) - self.hand) if self.hand else []
        self.with_unseen = {c: [w for w in self.rare.get(c, []) if c in w] for c in self.unseen}

    def _csv(self, p):
        with open(f"{NAMES}/{p}", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def _corpus(self, sentences=None):
        """Sentences clean_text.py let through: none shares a passage with a test line or a held-back writer's."""
        self.hand, out = set(), []
        with open(f"{DATA}/fidel/train_labels.csv", encoding="utf-8-sig") as f:
            for x in csv.DictReader(f):
                if x["type"].strip().lower() == "handwritten":
                    self.hand |= set(x["line_text"])
        if sentences is not None:
            return [x for x in map(self.clean, sentences) if len(x) > 3]
        for n, most in (
            ("fidel", 45000),
            ("wiki", 15000),
            ("web", 15000),
        ):  # each worker takes its own share, to spare memory
            with open(f"{DATA}/drawn/{n}.txt", encoding="utf-8") as f:
                a = f.read().splitlines()
            out += a if most is None or len(a) <= most else self.r.sample(a, most)
        for p in glob.glob(f"{DATA}/corpus/*.txt"):
            with open(p, encoding="utf-8", errors="ignore") as f:
                out += [x for x in f if len(x) > 8]
        return [x for x in map(self.clean, out) if len(x) > 3]

    def clean(self, s):
        return re.sub(r"\s+", " ", "".join(c if c in self.ok else " " for c in s)).strip()

    # ---- pieces
    def name(self, n=None):
        r = self.r
        if r.random() < 0.15:
            return r.choice(self.people)
        t = r.choice(["አቶ ", "ወ/ሮ ", "ወ/ሪት ", "ዶ/ር ", "ኢንጂነር ", "ሻምበል ", "ቄስ "]) if r.random() < 0.25 else ""
        return t + " ".join(r.choice(self.names) for _ in range(n or r.choice([2, 3, 3])))

    def date(self):
        r = self.r
        d, m, y = r.randint(1, 30), r.randint(1, 13), r.randint(1950, 2019)
        return r.choice(
            [
                f"{d:02}/{m:02}/{y}",
                f"{d}/{m}/{y}",
                f"{d}-{m}-{y}",
                f"{d}/{m}/{y % 100:02}",
                f"{d:02}/{m:02}/{y} ዓ.ም",
                f"{d}.{m}.{y}",
                f"{r.choice(MONTHS)} {d} ቀን {y} ዓ.ም",
                f"{r.choice(MONTHS)} {d}/{y}",
                f"{r.choice(DAYS)} {r.choice(MONTHS)} {d} ቀን {y} ዓ.ም.",
                f"{r.choice(MONTHS)} {geez(d)} ቀን {geez(y)} ዓ.ም",
            ]
        )

    def money(self):
        r = self.r
        n = int(10 ** r.uniform(1, 6.5))
        c = r.choice(["00", "50", f"{r.randint(0, 99):02}"])
        w = words(n % 100000 or 7)
        return r.choice(
            [
                f"{n:,}.{c}",
                f"{n:,}.{c} ብር",
                f"ብር {n:,}",
                f"{n}",
                f"ብር {n:,}.{c}",
                f"{w} ብር",
                f"{w} ብር ከ{c} ሳንቲም",
                f"{n:,}/{w}/ ብር",
                f"ETB {n:,}.{c}",
            ]
        )

    def code(self):
        r = self.r
        dig = lambda k: "".join(r.choice("0123456789") for _ in range(k))
        L = lambda k: "".join(r.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(k))
        reg = r.choice(["አአ", "ኦሮ", "አማ", "ትግ", "ደቡ", "ኢት", "AA", "OR", "AM", "ET"])
        return r.choice(
            [
                f"09{dig(8)}",
                f"07{dig(8)}",
                f"+251 9{dig(2)} {dig(6)}",
                f"011-{dig(3)}-{dig(4)}",
                dig(10),
                dig(13),
                f"1000{dig(9)}",
                f"{reg} {r.randint(1, 5)}-{L(1)}{dig(5)}",
                f"{r.randint(1, 5)}-{dig(5)} {reg}",
                f"{L(3)}/{dig(4)}/{dig(2)}",
                f"{L(2)}{dig(6)}",
                f"{r.choice(['መ', 'ቁ', 'አ', 'ን'])}/{dig(4)}/{dig(2)}",
                f"No. {dig(6)}",
                f"JT{L(2)}{dig(2)}{L(1)}{dig(9)}",
                f"{dig(3)}/{dig(4)}",
                dig(r.randint(1, 6)),
            ]
        )

    def value(self):
        r, k = self.r, self.r.random()
        if k < 0.25:
            return self.name()
        if k < 0.42:
            return self.date()
        if k < 0.55:
            return self.money()
        if k < 0.72:
            return self.code()
        if k < 0.82:
            return r.choice(self.places)
        if k < 0.94:
            return r.choice(VALUES)
        return r.choice(CARS + self.latin)

    def field(self):
        """(printed label, handwritten or typed value)"""
        r = self.r
        return r.choice(LABELS) + r.choice([":", "፡", " :", "፡-", ":-", "", " -", "/"]), self.value()

    def random_fidel(self):
        """No language at all: every letter equally often. Stops the model guessing from habit."""
        r = self.r
        return " ".join("".join(r.choice(self.eth) for _ in range(r.randint(1, 7))) for _ in range(r.randint(1, 6)))

    def prose(self, lo=1, hi=11):
        r = self.r
        n = r.randint(lo, hi)
        if self.rare_keys and r.random() < 0.22:
            w = [
                r.choice(self.rare[r.choice(self.rare_keys)]) if r.random() < 0.5 else r.choice(self.words)
                for _ in range(n)
            ]
            return " ".join(w)
        if not self.sent:
            return r.choice(LETTER)
        w = r.choice(self.sent).split()
        i = r.randint(0, max(0, len(w) - n))
        return " ".join(w[i : i + n])

    def uncommon(self):
        """Words with a letter handwriting never showed: real words where there are any, else a word with one letter changed."""
        r, out = self.r, []
        for _ in range(r.randint(1, 5)):
            if not self.unseen or r.random() < 0.35:
                out.append(r.choice(self.words))
                continue
            c = r.choice(self.unseen)
            if self.with_unseen[c] and r.random() < 0.6:
                out.append(r.choice(self.with_unseen[c]))
                continue
            w = list(r.choice(self.words))
            w[r.randrange(len(w))] = c
            out.append("".join(w))
        return " ".join(out)

    def verse(self):
        """Ge'ez numerals the way they are written: chapter and verse, years, dates, list numbers."""
        r, g = self.r, lambda a, b: geez(self.r.randint(a, b))
        n = r.choice(
            [
                lambda: f"{g(1, 150)}{r.choice(['፥', ' ፥ ', '፡', ':', '÷'])}{g(1, 60)}",
                lambda: f"{g(1, 60)}-{g(1, 99)}",
                lambda: g(1900, 2020) + r.choice([" ዓ.ም", " ዓ.ም.", ""]),
                lambda: f"{r.choice(MONTHS)} {g(1, 30)}",
                lambda: g(1, 40) + r.choice([".", "፡", "ኛ", ")"]),
                lambda: g(1, 9999),
            ]
        )()
        a, b = self.prose(1, 5), self.prose(1, 4)
        return r.choice([f"{a} {n} {b}", f"{a} {n}", f"{n} {a}", f"({a} {n})", f"{a} {n} ፤ {b}"])

    def cell(self):
        """What a table's cell or a small box holds."""
        r = self.r
        return r.choice(
            [
                str(r.randint(0, 99)),
                str(r.randint(1, 9999)),
                f"{r.randint(1, 99999):,}.00",
                self.date(),
                r.choice(self.words),
                f"{r.randint(1, 20)}.",
                f"{r.randint(1, 9)}.{r.randint(1, 9)}",
                "✓" if "✓" in self.ok else "1",
                r.choice(self.eth),
            ]
        )

    def line(self):
        s = self._line()
        if s.endswith("።") and self.r.random() < 0.3:
            s = s[:-1] + "፡፡"  # the full stop most typists really type
        return s

    def _line(self):
        r, k = self.r, self.r.random()
        if k < 0.17:
            s = self.clean(self.uncommon() if k < 0.09 else self.verse() if k < 0.14 else self.cell())
            return s if s else self._line()
        k = r.random()
        if k < 0.55:
            s = self.prose()
        elif k < 0.63:
            s = self.random_fidel()
        elif k < 0.73:
            s = " ".join(self.field()) if r.random() < 0.6 else "  ".join(" ".join(self.field()) for _ in range(2))
        elif k < 0.85:
            s = self.value()
        elif k < 0.89:
            s = r.choice(OFFICES)
        elif k < 0.92:
            s = r.choice(LETTER)
        elif k < 0.94:
            s = f"{r.randint(1, 40)}{r.choice(['.', ')', '/', '፡'])} " + self.prose(1, 7)
        elif k < 0.96:
            s = self.prose(1, 4) + r.choice([" (", "/"]) + r.choice(CARS + self.latin) + ")" * r.randint(0, 1)
        elif k < 0.975:
            s = " ".join(geez(r.randint(1, 9999)) for _ in range(r.randint(1, 3)))
        else:
            s = "፡".join(self.prose(2, 7).split()) + r.choice(["፡፡", "።", ""])
        s = self.clean(s)
        return s if s else self._line()


if __name__ == "__main__":
    from training.recogniser.model import vocab

    t = Text(vocab(META), 1)
    print(len(t.sent), "sentences", len(t.words), "words", len(t.rare_keys), "rare letters")
    for _ in range(25):
        print(" ", t.line())
