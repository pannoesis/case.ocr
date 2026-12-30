"""What forms say and how they are filled, by kind of office.

A form line is a list of pieces: ("p", printed text), ("h", handwritten or typed answer),
("c", an answer written one letter to a box), ("t", a tick box, which is drawn but is not text).
"""

FIELDS = {
    "licence registration": """የአመልካች ሙሉ ስም/Full Name|የንግድ ስም/Trade Name|የንግድ ሥራ መደብ|የንግድ ፈቃድ ቁጥር/Licence No.|የምዝገባ ቁጥር/Registration No.|የተመዘገበ ካፒታል በብር|ፈቃዱ የተሰጠበት ቀን/Date of Issue|የሚታደስበት ቀን|የድርጅቱ አድራሻ|
የሥራ አስኪያጁ ስም|የግብር ከፋይ መለያ ቁጥር/TIN|የመንጃ ፈቃድ ቁጥር/Driving Licence No.|የፈቃድ ደረጃ/Category|የደም ዓይነት/Blood Group|የሚያበቃበት ቀን/Expiry Date|የማሠልጠኛ ተቋም ስም|የተሽከርካሪ ሰሌዳ ቁጥር/Plate No.|የሻንሲ ቁጥር/Chassis No.|የሞተር ቁጥር/Engine No.|የመጫን አቅም""",
    "government": """የአባወራ/እማወራ ስም|የቤተሰብ ብዛት|የነዋሪነት መታወቂያ ቁጥር/ID No.|የትውልድ ቦታ/Place of Birth|የትውልድ ቀን/Date of Birth|ዜግነት/Nationality|ጾታ/Sex|የአገልግሎቱ ዓይነት|የአመልካች ፊርማ/Signature|ክልል/Region|ዞን/ክፍለ ከተማ/Zone|ወረዳ/Woreda|ቀበሌ/Kebele|የቤት ቁጥር/House No.|
የፓስፖርት ቁጥር/Passport No.|የጉዞ ምክንያት|የአደጋ ጊዜ ተጠሪ/Emergency Contact|የእናት ሙሉ ስም|የሟች ስም|የተጋቢዎች ስም|የምስክር ስም|የመዝጋቢው ስም|ፋይዳ ቁጥር/FAN""",
    "insurance": """የመድን ገቢው ስም/Name of Insured|የፖሊሲ ቁጥር/Policy No.|የካሳ ጥያቄ ቁጥር/Claim No.|የአደጋው ቀንና ሰዓት/Date and Time of Accident|የአደጋው ቦታ/Place of Accident|የአሽከርካሪው ስም/Driver's Name|የተጎዳው ክፍል|የጉዳቱ ግምት በብር/Estimated Loss|የሦስተኛ ወገን ስም|የሰሌዳ ቁጥር|
የፖሊስ ጣቢያ ስም|የትራፊክ ፖሊስ ስምና ማዕረግ|የጥገና ጋራዥ ስም|የአረቦን መጠን/Premium|የሽፋን ዓይነት/Cover|የመድን ዘመን/Period of Insurance|ከ/From|እስከ/To|የገማቹ ስም|የዕቃ መለዋወጫ ዋጋ|የእጅ ዋጋ/Labour|ተቀናሽ/Excess""",
    "bank": """የሒሳብ ባለቤት ስም/Account Holder|የሒሳብ ቁጥር/Account No.|ቅርንጫፍ/Branch|የገንዘቡ መጠን በአሃዝ/Amount in Figures|የገንዘቡ መጠን በፊደል/Amount in Words|ገቢ አድራጊ/Deposited by|ተቀባይ/Beneficiary|የቼክ ቁጥር/Cheque No.|የማጣቀሻ ቁጥር/Reference No.|የብድር ዓይነት|የብድር መጠን|
የወለድ መጠን|የዋስ ስም/Guarantor|ወርሃዊ ገቢ/Monthly Income|የገቢ ምንጭ/Source of Income|የሒሳብ ዓይነት/Account Type|ቀን/Date|የገንዘብ ከፋይ ፊርማ|የላኪ ስም/Sender|የተቀባይ ስልክ ቁጥር""",
    "legal": """የከሳሽ ስም|የተከሳሽ ስም|የመዝገብ ቁጥር/File No.|የፍርድ ቤቱ ስም|የክሱ ምክንያት|የጠበቃ ስም|የሻጭ ስም|የገዢ ስም|የአከራይ ስም|የተከራይ ስም|የሽያጭ ዋጋ|የወር ኪራይ|ውሉ የተፈረመበት ቀን|የውክልና ሰጪ ስም|የውክልና ተቀባይ ስም|የምስክሮች ስምና ፊርማ|የካርታ ቁጥር|የቦታው ስፋት በካ.ሜ|አዋሳኞች|ቀጠሮ""",
    "tax": """የግብር ከፋዩ ስም|የግብር ዘመን/Tax Period|ጠቅላላ ገቢ/Gross Income|ተቀናሽ ወጪ|ግብር የሚከፈልበት ገቢ|የተጨማሪ እሴት ታክስ/VAT 15%|ዊዝሆልዲንግ/Withholding|የሚከፈል ግብር|ቅጣት|ወለድ|የደረሰኝ ቁጥር/Receipt No.|የገዢ ስም/Buyer|የገዢ ቲን ቁጥር/Buyer's TIN|የዕቃው ዝርዝር/Description|ብዛት/Qty|የአንዱ ዋጋ/Unit Price|ጠቅላላ ዋጋ/Total Price""",
    "health and school": """የታካሚው ስም/Patient Name|የካርድ ቁጥር/Card No.|ዕድሜ/Age|የሕመሙ ምልክት|የምርመራ ውጤት/Diagnosis|የታዘዘ መድኃኒት/Rx|የሐኪሙ ስም|የክትባት ቀን|ክብደት/Weight|የተማሪው ሙሉ ስም|የተማሪው መለያ ቁጥር|ክፍል/Grade|የትምህርት ዘመን|የወላጅ/አሳዳጊ ስም|አማካይ ውጤት/Average|ደረጃ/Rank|የርዕሰ መምህሩ ስም|የቀድሞ ትምህርት ቤት""",
    "work and stores": """የሠራተኛው ስም/Employee Name|የሥራ መደብ/Position|የደመወዝ መጠን/Salary|የቅጥር ቀን|የዕረፍት ዓይነት|የዕረፍት ቀናት ብዛት|የጠያቂው ክፍል|የዕቃው ዓይነት/Item|መለኪያ/Unit|የተጠየቀ ብዛት|የተሰጠ ብዛት|ያስረከበው|የተረከበው|የግዥ ጥያቄ ቁጥር|የመጋዘን ኃላፊ|የአቅራቢው ስም""",
}
SENTENCES = """እኔ {name} የተባልኩ አመልካች|እኔ ስሜ ከዚህ በላይ የተጠቀሰው {name} በ{place} ከተማ ነዋሪ ስሆን|በቀን {date} በደረሰው አደጋ|ብር {money} ብቻ የተቀበልኩ መሆኑን በፊርማዬ አረጋግጣለሁ።|ከ{date} እስከ {date} ድረስ የሚጸና|አቶ/ወ/ሮ {name} በተባሉት ግለሰብ|
የሰሌዳ ቁጥሩ {code} የሆነ ተሽከርካሪ|በ{place} ክፍለ ከተማ ወረዳ {num} የቤት ቁጥር {code}|ይህ ውል ዛሬ {date} በ{place} ተፈረመ።|ሻጭ {name} ለገዢ {name} ሸጠዋል።|ቁጥሩ {code} በሆነ ደረሰኝ ብር {money} ተከፍሏል።|የውሉ ዋጋ ብር {money} ሲሆን|በመዝገብ ቁጥር {code} በቀን {date} በዋለው ችሎት|
ተከራይ በየወሩ ብር {money} ይከፍላል።|ከዚህ በላይ የተገለጸው ትክክል ስለመሆኑ {name} ፊርማ|ለ{name} ስልክ ቁጥር {code}|ጉዳዩ፡- {word} ይመለከታል|የዋስትናው መጠን ብር {money} ነው።|I, {name}, the undersigned|በእኛ በኩል {name} ተወክለዋል|ለ{num} ወራት የሚቆይ|ቁጥር {code} ቀን {date}|Ref. No. {code} Date {date}|Received from {name} ETB {money}""".replace(
    "\n", ""
).split("|")
CHOICES = """ወንድ/ሴት|ያገባ/ያላገባ/የተፋታ|አዎ/የለም|አዲስ/እድሳት/ምትክ|የግል/የንግድ/የመንግሥት|ቁጠባ/ተንቀሳቃሽ|ሙሉ ሽፋን/የሦስተኛ ወገን|Male/Female|Yes/No|New/Renewal|Single/Married|በጥሬ ገንዘብ/በቼክ/በሒሳብ|አውቶሞቢል/የጭነት/የሕዝብ|ኢትዮጵያዊ/የውጭ ዜጋ|ዋና/ቅጂ|Cash/Cheque/Transfer|ደረጃ 1/ደረጃ 2/ደረጃ 3""".replace(
    "\n", ""
).split("|")
FIELDS = {k: [x for x in v.replace("\n", "").split("|") if x] for k, v in FIELDS.items()}


def fit(label, T):
    """An answer of the kind the question asks for."""
    r, h = T.r, lambda *w: any(x in label for x in w)
    if h("በፊደል", "Words"):
        from training.recogniser.text import words

        return words(r.randint(1, 99999)) + r.choice([" ብር", " ብር ብቻ", " ብር ከ" + str(r.randint(1, 99)) + " ሳንቲም"])
    if h("ቀን", "ዘመን", "ቀጠሮ", "Date", "Period", "ከ/From", "እስከ"):
        return T.date()
    if h("ቁጥር", "No.", "TIN", "ቲን", "FAN"):
        return T.code()
    if h(
        "ዋጋ", "መጠን", "ገቢ", "ብር", "ካፒታል", "ግብር", "ወጪ", "ኪራይ", "ታክስ", "ደመወዝ", "ቅጣት", "ወለድ", "ተቀናሽ", "Price", "Withholding"
    ):
        return T.money()
    if h("ብዛት", "ዕድሜ", "ክብደት", "ስፋት", "ደረጃ", "ክፍል/", "ውጤት/", "አቅም"):
        return str(r.randint(1, 400))
    if h("ስም", "ገቢ አድራጊ", "ተቀባይ", "ያስረከበው", "የተረከበው", "ተጠሪ", "Name", "ኃላፊ", "Guarantor"):
        return T.name()
    if h("ቦታ", "አድራሻ", "ክልል", "ዞን", "ወረዳ", "ቅርንጫፍ", "ቤት"):
        return r.choice(T.places)
    return T.prose(1, 5) if r.random() < 0.6 else T.value()


def line(T):
    r, k = T.r, T.r.random()
    end = lambda s: s + r.choice([":", "፡", " :", "፡-", ":-", "", "", " -"])
    lab = lambda: (lambda s: s if r.random() < 0.55 else s.split("/")[0])(r.choice(FIELDS[r.choice(sorted(FIELDS))]))
    if k < 0.38:  # question and answer, once or twice on the line
        out = []
        for _ in range(r.choice([1, 1, 1, 2, 2, 3])):
            l = lab()
            out += [("p", end(l)), ("b", "") if r.random() < 0.22 else ("h", fit(l, T))]  # many blanks stay empty
        return out
    if k < 0.66:  # a printed sentence with its blanks filled in
        out, s = [], r.choice(SENTENCES)
        while "{" in s:
            a, b = s.split("{", 1)
            n, s = b.split("}", 1)
            v = {
                "name": T.name,
                "date": T.date,
                "money": T.money,
                "code": T.code,
                "place": lambda: r.choice(T.places),
                "num": lambda: str(r.randint(1, 40)),
                "word": lambda: T.prose(1, 4),
            }[n]()
            out += ([("p", a)] if a.strip() else []) + [("h", v)]
        return out + ([("p", s)] if s.strip() else [])
    if k < 0.78:
        l = lab()
        return [("p", end(l)), ("c", fit(l, T).replace(" ", "")[:16])]
    if k < 0.9:  # tick boxes
        out = [("p", end(lab()))] if r.random() < 0.5 else []
        for c in r.choice(CHOICES).split("/"):
            out += [("t", ""), ("p", c)] if r.random() < 0.8 else [("p", c), ("t", "")]
        return out
    n, q = r.randint(1, 30), r.randint(1, 60)  # a row of a table
    u = r.randint(5, 90000)
    return [(r.choice("ph"), str(n)), ("h", T.prose(1, 4)), ("h", str(q)), ("h", f"{u:,}.00"), ("h", f"{u * q:,}.00")]
