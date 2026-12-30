"""Lines of typed agreements, statutes and letters, as a phone sees them in a stapled bundle.

  mixed    Amharic prose with English terms inside: Latin sans amid Fidel, brackets, abbreviations, the Ethiopic comma right behind a Latin word
  lifted   the page lifts at one corner: the line dips and climbs with its neighbours, the focus goes at one end, the light is grey and uneven
  clause   clause numbers with or without room behind them, underlined headings, law numbers, clock and percent figures, slashes in abbreviations
  marked   a round office stamp, a signature or a brown stain across part of the line

  c = Contracts(gen); c.line() -> (ink coverage, text, False), as Gen.line gives it. What is on the paper but is no text goes to gen.frame, and
  gen.after holds what the camera does to this one line, so that Gen's own check (seen) looks at the finished picture. With gen.after set, Gen
  leaves out its worn copies, hard bends and bad scanners: two kinds of damage on one line hide letters that the label still names.

Every name, number, company and term here is made up or a common word. The label holds just the marks that were drawn: ፣ is never written as a
comma, and room in the line is one space however wide. held=True draws only from the sentences, words and fonts kept for the test set.

Two checks stand between a picture and its label: whole() on the crop as it is cut, kept() on the crop that straight() makes of it.
"""

import os
import random
import re
import zlib

import cv2
import numpy as np
from PIL import Image, ImageDraw

from training.recogniser.damage import noise
from indra_ocr.rec_preproc import PAD_X, PAD_Y, crop_line
from training.recogniser import straight
from training.recogniser.draw import EM, eth
from training.recogniser.text import MONTHS, ONES, TENS, geez, words

BASE, HIGH = 3 * EM, 5 * EM  # the line stands in the middle of five rows' room, its neighbours round it
KINDS = {"mixed": 0.4, "lifted": 0.25, "clause": 0.2, "marked": 0.15}
# The type of typed agreements: book faces most often, plain sans faces now and then. No display or handwriting face, none whose letters turn into
# the same blot at 32 pixels, none with a space's room built into its comma: the label would name what the picture does not show.
BOOK = "AbyssinicaSIL-Regular AbyssinicaSIL-Connected-Regular Brana-Regular gfzemenu EthiopicLessan-Regular WaldbaWookianos-Regular NotoSerifEthiopic-Regular NotoSerifEthiopic-Bold NotoSerifEthiopic-ExtraCondensed ShiromedaSerif-Regular".split()
SANS = "NotoSansEthiopic-Regular NotoSansEthiopic-Bold NotoSansEthiopic-ExtraCondensed Shiromeda-Regular Shiromeda-Bold Entoto Meaza".split()
HELD_BOOK, HELD_SANS = (
    "Tayitu WaldbaJiret-Regular".split(),
    "Godana-Regular Menbere-VariableFont_wght AdwaSansSerif-Regular".split(),
)  # for the test set alone
HELD_LAT = ("Lato-Regular", "LiberationSansNarrow", "DejaVuSansCondensed", "DejaVuSerifCondensed")
name = lambda p: os.path.splitext(os.path.basename(p))[0]

TERMS = """air freight|annex|annual audit|arbitration clause|asset register|bank guarantee|bill of lading|bid bond|board resolution|branch office|brand licence|building permit|bulk storage|business plan|call centre|cargo handling|cash flow|civil works|claims handling|
cold chain|collateral|commissioning|compliance review|concrete mixing|construction supervision|consulting|container terminal|cooperative union|corporate bond|cost sharing|credit facility|crop insurance|customs clearance|delivery note|demurrage|depreciation|
design review|dispute settlement|distribution network|drip irrigation|due diligence|e-commerce|e-learning|electrical installation|energy audit|environmental impact assessment|equity|escrow account|exclusive agent|export promotion|façade|facility management|
feasibility study|field survey|financial leasing|fleet tracking|food processing|force majeure|franchise|freight forwarding|full-time|garment|generator set|good will|gross margin|ground handling|health screening|hotel management|human resources|import permit|indemnity|
industrial park|inspection report|installment|insurance broker|interior finishing|internal control|inventory|investment incentive|invoice discounting|irrigation scheme|job description|key performance indicators|labour relations|land lease|laundry|lease agreement|letter of credit|liability|
life cycle|liquidated damages|livestock feed|loan agreement|logistics corridor|maintenance|market research|material testing|medical equipment|memorandum of understanding|micro finance|milling|mineral exploration|mobile money|mortgage|net income|non-disclosure|nursery|
occupational safety|office furniture|offshore|online booking|operating lease|packaging|part-time|payment terminal|payroll|performance bond|pharmaceutical|pipeline|poultry|power purchase agreement|power supply|preventive maintenance|pricing policy|private equity|procurement|
project finance|property valuation|public relations|purchase order|quality control|quantity surveying|quarry|quotation|real estate|recruitment|recycling|registered mail|reinsurance|renewable energy|repair shop|retention money|risk management|road freight|royalty|safety training|
sales contract|sanitary fittings|security deposit|seed capital|service charge|shareholder|shipping agent|site clearance|social security|solar panel|spare parts|stamp duty|steel structure|stock exchange|storage yard|sub-lease|supply chain|surveying|switchgear|tax exemption|
technical support|telecom|tender document|term deposit|test drive|textile|third party|timber|tour operator|trade union|training manual|transit|translation|transmission line|trust fund|turnkey|tyre retreading|utility bill|vaccination|valuation|veterinary|villa|vocational training|voucher|
warehouse receipt|warranty|waste collection|water drilling|web design|welding|wholesale|withholding|work permit|working capital|zoning|affidavit|alarm system|aluminium profile|billing|bookkeeping|call option|cashier|clerk|deed of gift|fire fighting|fulfilment|
gravel|illumination|influenza|kiln|landfill|legal aid|minimum order|millet|oil seeds|overall limit|parcel|pilot trial|pollution|refill|rolling stock|sterile|tarpaulin|terrazzo|till roll|turbine|village bank|windmill|yield""".replace(
    "\n", ""
).split("|")
# Plain words of offices, trades and agreements, for terms no list foresees. Every one was put here by hand: a reader offers what it was taught.
WORDS = """ability absence academy acceptance access accident account accuracy acre action active actual addendum addition address adjustment admission advance advertising advice adviser affair affiliate agency agenda agent agreement
agriculture airline airport alarm allocation allowance alloy alteration alternative amendment amount analysis animal annual antenna apartment apparel appeal appliance applicant application appointment appraisal approval architect
archive area arrears arrival article artisan assembly assessment asset assignment assistant associate assurance attachment attendance attorney auction auditor authority automatic availability average aviation award awning bakery
balance bank banner bargain barley barrel barrier basic basin batch battery beam bearing bedding beneficiary benefit beverage bidder bill binding biscuit bitumen blanket block board boiler boiling bonus booking border borehole
borrower bottling boundary brand brewery brick bridge briefing brochure broker budget builder building bulletin bundle burner business butter buyer cabin cabinet cable calculation calendar calibration campaign cancellation
candidate capacity capital carpet carrier carton cash casting catalogue catering cattle ceiling cement census central cereal certificate chain chairman chamber channel charter chemical chicken chimney civil claim claimant
classroom clause clay clearing client climate clinic closing clothing coating coffee collection college colliery column combine commerce commercial commission commitment committee commodity common communication community company
comparison compensation competition complaint complete component computer condition conduct conference confidential confirmation connection consent consignee consignment consortium construction consultant consumer contact
container content contingency contract contractor contribution control convention conversion conveyor cooling cooperation copper copy corner corporate correction corridor cost cotton council counter country county courier court
cover crane credit creditor crew criteria crop crushing cultivation currency current customer cutting cycle cylinder dairy damage data database date dealer debit debt debtor decision declaration decoration deduction default defect
deficit definition delay delegate delivery demand demolition department deposit depot design desk detail detergent development device diesel digital dinner director directory disclosure discount dismissal display disposal distance
distillery distribution district dividend division document domestic donor door double download draft drainage drawing dredging drill driver duplicate duration duty dwelling economy edition editor education efficiency elevator
eligible embankment emergency employee employer enclosure energy engine engineer enterprise entity entry envelope equipment erection error escalation estate estimate evaluation evidence examination excavation excess exchange
exclusion execution exemption exhibition expansion expense experience expert expiry export extension external extract fabric facility factory failure fair family farm fattening fee feed fencing fertilizer fiber field file filling
film filter final finance finding finishing firm fiscal fishery fitting fixed fleet flexible flight floor flooring florist flour flower folder following food foreign forest form formula foundation fountain frame framework freezer
freight frequency fruit fuel full function fund funding furnishing furniture future gallery garage garden gasoline gate gazette general ginger glass glazing goods governance government grading grain grant graphic green grinding
grocery gross ground group growth guarantee guarantor guard guest guide guideline gypsum hall handling handover harbour hardware harvest hazard heading health hearing heating heir herb hiring holding holiday honey horticulture
hospital hostel hour house housing hygiene identity illegal illness image import improvement inability incident income increase independent index individual industry inflation information infrastructure injury ink inland
innovation input inquiry inspection inspector installation institute instruction instrument insulation insurance insurer interest interim internal internet interpreter interview investigation investor invitation invoice iron
island issue item itinerary jacket jewellery joint journal journey judgment jurisdiction justice kerosene kilometer kitchen knitting laboratory labour ladder land landlord language latrine launch lawyer layer layout leadership
leaflet learning leather ledger legal legislation lender length lessee lessor letter level levy liaison library licence lien lift lighting lime limit limitation limited line linen liquid list literature litigation livestock
loading loan lobby local location lodging logistics lorry loss lubricant luggage lumber machine machinery magazine mail maintenance maize management manager mandate manual manufacturing marble margin marine marketing marking
material maturity maximum meal measure mechanical media mediation medicine meeting member membership memorandum merchant merger metal meter method metric military mill mineral minimum mining minister minor minute mixer mobile
model modern modification module moisture monitoring month mortar motor museum mutual narrative nation natural negotiation network nominal nominee normal notary notice notification number nurse nutrition objection objective
obligation occupancy offer office officer official operation operator opinion option order ordinary organic organization origin original outlet outline output outsourcing overdraft overhead overtime owner ownership oxygen package
paint painting pallet panel paper paragraph parking partial participant partner partnership party passenger patent patient pattern paving payable payment penalty pension percent performance period permanent permission person
personnel petition petroleum pharmacy phase photocopy physical pillar pilot planning plant plaster plastic platform plumbing plywood police policy polish portable portion position possession postal potato powder practice premises
premium preparation prescription presentation president pressure principal printing priority private procedure proceeding process processing producer product production profession profile profit program progress prohibition
project promotion proof property proposal prospectus protection protocol provider province provision public publication publisher pump purchase purchaser purpose qualification quality quantity quarter quorum rail railway ranch
range rate ratio reading receipt receivable reception recipient recommendation record recovery redemption reduction reference refinery reform refrigeration refugee refund region register registrar registration regular regulation
rehabilitation reimbursement rejection release reliable relief relocation remedy reminder remittance removal remuneration renewal renovation rental repair repayment replacement report representative reputation request requirement
research reserve reservoir resident resignation resource response responsibility restaurant restoration restriction result retail retailer retirement return revenue review revision revocation reward rice rigging right rim risk
river road roasting roll roller roofing room rotation route routine rubber rule rural sack safety salary sale sample sand satellite saving sawmill scaffolding schedule scheme scholarship school science scope screen screening seal
season seat secretary section sector security selection seller seminar senior separate sequence serial series service session settlement severance sewage sewing share sheet shelf shelter shift shipment shipper shop shortage
showroom signature signing silk silver simple single site skill slab small smelting soap social software soil solution source space special specialist specification speed spice spillage sport spraying stadium staff stainless stall
standard station stationery statistics status statute steam steel stitching stock stone storage store strategy stream street strength structure studio study subcontract subject submission subscriber subsidiary subsidy substation
successor sugar suitability summary supervisor supplement supplier supply support surface surplus surrender survey suspension system table tailor tank tannery target tariff taxation taxpayer teacher team technical technician
technology telephone television temporary tenancy tenant tender terminal termination terms territory testing theatre theft tile tilling timing title toilet toll tomato tool total tourism tourist tower tracing tractor trade
trademark trader traffic trailer training transaction transfer transformer transmission transport travel treasury treatment treaty tribunal trillion truck trustee tuition tunnel turnover tyre umbrella unanimous undertaking uniform
union unit university unlimited unloading update upgrade upholstery urban usage utility vacancy vacation validity value valve variation vegetable vehicle vendor ventilation venture vessel violation visitor visual volume volunteer
voting wages waiver wall wallet warehouse warning washing waste watch water waterproofing weaving weekly weight welfare wheat wheel width wildlife willing winding window wire wiring witness wood woollen worker workforce workshop
writing yearly zone""".split()
SHORT = """VAT|TOT|ERP|CRM|CCTV|GPS|SMS|USD|EUR|ETB|ISO|LPG|SIM|ATM|POS|FOB|CIF|EIA|MoU|NGO|PLC|S.C.|Ltd.|Co.|Inc.|TOR|RFQ|BoQ|KPI|HR|PR|QA/QC|O&M|B2B|EPC|PPE|WHO|UPS|LED|HVAC|MRI|X-ray|PhD|MBA|BSc|IPO|SLA|HACCP|CNC|PVC|HDPE|kWh|kVA|MW|m2|km|kg|No.|Art.|24/7|Wi-Fi|e-mail|4x4|3PL|URL|USB|PDF""".split(
    "|"
)
# Pieces of legal and office Amharic, written for this file; {t} an English term, {n} a small number.
SAY = """በዚህ ውል አንቀጽ {n} መሠረት|ተዋዋይ ወገኖች በሙሉ ፈቃዳቸው|ውል ሰጪ ለውል ተቀባይ|ከውሉ ቀን ጀምሮ|በጽሑፍ ካላሳወቀ በቀር|ግዴታውን ባይወጣ|ውሉ ይቋረጣል|ኪራዩን በየሦስት ወሩ ይከፍላል|የዋስትና ገንዘብ ተመላሽ ይሆናል|አለመግባባት ቢፈጠር በስምምነት ይፈታል|ጉዳዩ ለሽምግልና ይቀርባል|
ሥራውን በወቅቱ ካላጠናቀቀ|የሚፈለግበትን ግብርና ታክስ|ንብረቱን በጥሩ ሁኔታ ይጠብቃል|የእድሳት ወጪ በተከራይ ይሸፈናል|ለሦስተኛ ወገን ማስተላለፍ አይችልም|ሁለት ምስክሮች ባሉበት ተፈረመ|በእያንዳንዱ ገጽ ላይ ተፈርሟል|የውሉ ዘመን {n} ዓመት ነው|አቅራቢው ዕቃውን በ{n} ቀናት ውስጥ ያስረክባል|ገዢው ቅድመ ክፍያ ይፈጽማል|
የ{t} አገልግሎት መስጠት|{t} እና ተዛማጅ ሥራዎች|በ{t} ዘርፍ መሰማራት|የ{t} ውል መፈራረም|ከ{t} ጋር የተያያዙ ሥራዎችን ማከናወን|{t} ማቅረብ እና መግጠም|የማማከር ሥራ ({t})|የጥራት ቁጥጥር ({t}) ማካሄድ|{t}ን ጨምሮ|ስለ {t} ሥልጠና መስጠት|የሠራተኞች ቅጥርና ስንብት|ዓመታዊ በጀት ማጽደቅ|የቦርዱ ሰብሳቢ በሌለበት ምክትሉ|
ድምፅ እኩል በሆነ ጊዜ|ስብሰባው በድጋሚ ይጠራል|ቃለ ጉባኤው ይፈረማል|የመዝገብ አያያዝ ሥርዓት|በገለልተኛ ባለሙያ ይመረመራል|ቅሬታ ያለው ወገን|ይግባኝ ማቅረብ ይችላል|ከዚህ በፊት የወጡ መመሪያዎች ተሽረዋል|ይህ ደንብ ከጸደቀበት ቀን ጀምሮ የጸና ይሆናል|በአዋጁ የተሰጠው ትርጉም እንደተጠበቀ ሆኖ|አግባብ ባለው አካል ሲረጋገጥ|የመሬት ይዞታ ማረጋገጫ|
ዕዳና እገዳ የሌለበት መሆኑን|የውክልና ሥልጣን ተሰጥቷል|በባንክ በኩል ይከፈላል|ደረሰኝ ይሰጣል|ማስረጃዎችን አያይዞ ማቅረብ|የአካባቢ ጥበቃ ደንቦችን ያከብራል""".replace(
    "\n", ""
).split("|")
HEADS = """የውሉ ዓላማ|ትርጓሜ|የክፍያ ሁኔታ|የአከራይ ግዴታዎች|የተከራይ መብትና ግዴታ|የውል ማሻሻያ|ከአቅም በላይ የሆነ ምክንያት|የውል መቋረጥ|የቦርዱ ሥልጣንና ተግባር|የሂሳብ ምርመራ|ልዩ ልዩ ድንጋጌዎች|የተፈጻሚነት ወሰን|ስለ ሽምግልና|የንብረት ርክክብ|የዋስትና ሁኔታ|የሥራ ሰዓት|ቅጣት|መሸጋገሪያ ድንጋጌ|የተሻሩ ሕጎች|ስለ ምርጫ|
ጠቅላላ ድንጋጌ|የአባልነት መስፈርት|የቅሬታ አቀራረብ|የኪራይ ውል ስምምነት|የሽርክና ውል|የውስጥ ደንብ|የአገልግሎት ግዥ ውል|ማጠቃለያ""".replace("\n", "").split("|")
# The same two again, for the test set alone.
HELD_SAY = """ኮንትራክተሩ የሥራ መርሐ ግብሩን ያቀርባል|አሠሪው የመጨረሻ ርክክብ ይፈጽማል|በተስማሙበት ዋጋ መሠረት|የጉዳት ካሳ የመክፈል ኃላፊነት|ማስጠንቀቂያ በደብዳቤ ይሰጣል|ውሉ ከተፈረመ በኋላ በ{n} ቀናት|የመኪናው ባለቤትነት ይዛወራል|ተበዳሪው ብድሩን እስከ ሰኔ ወር|ወለዱ በየዓመቱ ይታሰባል|መያዣ የሆነው ቤት|የአክሲዮን ድርሻ ማስተላለፍ|
አዲስ አባል ለመቀበል|ምርጫው በምስጢር ይካሄዳል|የሥራ አመራር አባላት ብዛት {n} ነው|ገንዘብ ያዡ ሒሳቡን ይዘጋል|የውጭ ኦዲተር ይሾማል|ሪፖርቱን በየሩብ ዓመቱ|የእረፍት ጊዜ ክፍያ|ሠራተኛው የሙከራ ጊዜውን ሲጨርስ|የደመወዝ ጭማሪ ይደረጋል|የሥራ ልብስና ጫማ ያቀርባል|በሥራ ላይ ለሚደርስ አደጋ|ኮሚቴው ውሳኔውን ያሳውቃል|ጨረታው በግልጽ ይከፈታል|
አሸናፊው ድርጅት ዋስትና ያስይዛል|ዕቃው ጉድለት ከተገኘበት|በራሱ ወጪ ይተካል|መጋዘኑን ለሌላ አገልግሎት ማዋል|የውሃና የመብራት ሒሳብ|ቁልፉን መልሶ ያስረክባል|በ{t} ላይ የተመሠረተ|{t} ለመግዛት የወጣ ጨረታ|የ{t} ክፍል ኃላፊ|{t} እና መሰል ተግባራት|ለ{t} የሚውል በጀት|የቴክኒክ ድጋፍ ({t})|{t} ማከራየት እና ማደስ|ልዩ ሥልጠና ({t}) ይሰጣል|ከ{t} የሚገኝ ገቢ|
ሰነዱ በሦስት ቅጂ ተዘጋጅቶ|ፍርድ ቤት የመጨረሻ ውሳኔ ሲሰጥ|በሕግ አግባብ ይጠየቃል|የጋራ ሀብት ክፍፍል|ወራሾች በሙሉ ተስማምተው|የፈቃድ እድሳት ጥያቄ|ምስጢር የመጠበቅ ግዴታ|የትራንስፖርት ወጪን ይጨምራል""".replace(
    "\n", ""
).split("|")
HELD_HEADS = """የመያዣ ውል|የብድር ስምምነት|የሥራ ቅጥር ውል|ስለ ደመወዝና ጥቅማ ጥቅም|የአክሲዮን አከፋፈል|ስለ ትርፍና ኪሳራ|ስለ ጠቅላላ ጉባኤ|የአባላት መብት|ስለ ጸሐፊው ተግባር|ምስጢር ስለመጠበቅ|የማስረከቢያ ጊዜ|የዋጋ ማስተካከያ|የካሳ አከፋፈል|ስለ ፈቃድና ዕረፍት|የዲሲፕሊን እርምጃ|የጨረታ መመሪያ|ስለ መፍረስና ሒሳብ ማጣራት|የመኪና ሽያጭ ውል|
ተጨማሪ ስምምነቶች|የማኅበሩ አድራሻ|የበጀት ዓመት|ስለ ማስታወቂያ""".replace("\n", "").split("|")
CUT = """ፍ/ቤት|ት/ቤት|መ/ቤት|ክ/ከተማ|ክ/ሀገር|ወ/ሮ|ወ/ሪት|ዶ/ር|ም/ኃላፊ|ሥ/አስኪያጅ|ዋ/ሥ/አስኪያጅ|ም/ሥ/አስኪያጅ|ሥ/አመራር|ጠ/ሚኒስትር|ጠ/ፍ/ቤት|ከ/ፍ/ቤት|ፍ/ብ/ሕ/ቁ|ወ/ሕ/ቁ|ኃ/የተ/የግ/ማ|ኃላ/የተ/የግ/ማህበር|አ/ማ|ኅ/ሥ/ማህበር|ገ/ያዥ|ሒ/ሹም|ተ/እ/ታክስ|ጽ/ቤት|ፖ/ጣቢያ|ጤ/ጣቢያ|ብ/ክ/መንግሥት|ኮ/ል|ገ/ማርያም|ወ/ሥላሴ|ኃ/ማርያም|ተ/ሃይማኖት""".replace(
    "\n", ""
).split("|")
OFFICE = [
    "REGISTRY",
    "OFFICE",
    "BRANCH",
    "NOTARY",
    "CERTIFIED",
    "GENERAL",
    "SERVICE",
    "LEGAL AFFAIRS",
    "RECORDS",
    "ADMINISTRATION",
    "APPROVED",
]
SEAL = ["የሰነዶች ምዝገባ", "ጽሕፈት ቤት", "የሕግ አገልግሎት", "ዋና መምሪያ", "የመዝገብ ክፍል", "ማረጋገጫ", "አስተዳደር", "ቅርንጫፍ"]
held_ = lambda s, n=5: (
    zlib.crc32(s.encode()) % n == 0
)  # one term, word or abbreviation in five is for the tests alone, and one of the corpus' sentences in nine
step = lambda v: 1 / (1 + np.exp(-np.clip(v, -30, 30)))


class Contracts:
    def __init__(self, g, seed=0, held=False, only=None):
        self.g, self.only, self.r, self.rng = (
            g,
            only,
            random.Random(seed * 7919 + 17),
            np.random.default_rng(seed * 7919 + 17),
        )
        mine = lambda v, n=5: [x for x in v if held_(x, n) == held]
        ok = lambda v: [x for x in v if g.T.clean(x) == x]
        self.terms, self.words, self.short, self.cut = (ok(mine(v)) for v in (TERMS, WORDS, SHORT, CUT))
        self.say, self.heads, self.sent = (
            HELD_SAY if held else SAY,
            ok(HELD_HEADS if held else HEADS),
            mine(g.T.sent, 9),
        )
        self.alike = [
            w for w in self.words if re.search("ll|rn|m|il|li|fi|ff|tt|nn|ri|cl|vv|w", w)
        ]  # letters that a blur makes alike
        self.nums = [n for n in range(1, 41) if (n % 4 == 0) == held]  # of numbered headings, which are a whole label
        at = {name(p): p for p in g.F.eth}
        self.eth, self.often = zip(
            *[
                (at[n], w)
                for v, w in ((HELD_BOOK if held else BOOK, 3), (HELD_SANS if held else SANS, 1))
                for n in v
                if n in at
            ]
        )
        self.lat = [
            p
            for p in g.F.lat
            if not any(k in name(p) for k in ("Mono", "Courier", "ExtraLight"))
            and name(p) != "Ubuntu-Th"
            and name(p).startswith(HELD_LAT) == held
        ]
        self.sans = [
            p
            for p in self.lat
            if any(
                name(p).endswith(k)
                for k in (
                    "Sans-Regular",
                    "Lato-Regular",
                    "Ubuntu-R",
                    "SansNarrow-Regular",
                    "DejaVuSans",
                    "DejaVuSansCondensed",
                )
            )
        ]

    # ---- what the lines say
    def prose(self, lo, hi):
        """Some words of a sentence, or of the legal phrases above."""
        r = self.r
        if r.random() < 0.3:
            return self.fill(r.choice(self.say))
        w = re.sub("[A-Za-z*_<>|=\\\\]+", " ", r.choice(self.sent)).split()
        n = r.randint(lo, hi)
        i = r.randint(0, max(0, len(w) - n))
        s = " ".join(w[i : i + n]).strip("፣፤፡።.,:;፥/- ")
        return s if len(s) > 2 and not s.endswith((" እና", " ወይም")) else self.prose(lo, hi)

    def fill(self, s):
        return s.replace("{n}", str(self.r.randint(1, 30))).replace("{t}", self.term())

    def term(self):
        """An English term of one to three words, in the case people type it."""
        r, k = self.r, self.r.random()
        if k < 0.2:
            return r.choice(self.short)
        if k < 0.62:
            s = r.choice(self.terms)
        else:
            s = " ".join(
                r.choice(self.alike if r.random() < 0.6 else self.words) for _ in range(r.choice([1, 1, 2, 2, 3]))
            )
        k = r.random()
        return (
            s
            if k < 0.38
            else " ".join(w[:1].upper() + w[1:] for w in s.split())
            if k < 0.86
            else s[:1].upper() + s[1:]
            if k < 0.94
            else s.upper()
        )

    def stop(self):
        return self.r.choice(["።", "።", "።", "።", "፡፡", "፣", "፤", ""])

    def mixed(self):
        """A stretch of a list or a sentence with English terms in it, cut where the paper's edge cuts it."""
        r, k = self.r, self.r.random()
        mark = r.choices(["፣ ", "፤ ", ", ", "፣", "; ", " / "], [62, 10, 14, 7, 3, 4])[0]
        n = r.randint(1, 5)
        out = ""
        if k < 0.3:
            out = self.number() + r.choice(["", " ", " ", " "])
        for i in range(n):
            q = r.random()
            if q < 0.55:
                s = self.term()
            elif q < 0.68:
                s = f"{self.prose(1, 3)} ({self.term()})"
            elif q < 0.8:
                s = r.choice(["የ", "የ", "በ", "ለ", "ከ"]) + r.choice(self.short) + " " + self.prose(1, 3)
            elif q < 0.85:
                s = f"{self.term()}/{self.term()}"
            elif q < 0.9:
                s = f"“{self.term()}”" if r.random() < 0.5 else f'"{self.term()}"'
            else:
                s = self.prose(1, 4)
            out += s + (r.choice([" እና ", " ወይም ", mark]) if i == n - 2 and not s.startswith(("እና", "ወይም")) else mark)
        out = out.rstrip(" /")
        k = r.random()
        if k < 0.62:
            out = (
                out.rstrip("፣፤,;")
                + r.choice([" ", " ", mark])
                + self.prose(2, 6)
                + (self.stop() if r.random() < 0.5 else "")
            )
        elif k < 0.72:
            out = (
                out.rstrip("፣፤,; ") + r.choice([" ", mark]) + r.choice(self.terms).split()[0].split("-")[0] + "-"
            )  # the word goes on in the next line
        elif k < 0.8:
            out = out.rstrip("፣፤,; ") + self.stop()
        return out

    def number(self):
        r = self.r
        a, b, c = r.randint(1, 24), r.randint(1, 19), r.randint(1, 9)
        return r.choices(
            [
                f"{a}.{b}.",
                f"{a}.{b}",
                f"{a}.",
                f"{a}.{b}.{c}",
                f"{a})",
                f"({b})",
                f"{r.choice('ሀለሐመሠረሰሸቀበተ')})",
                f"{r.choice('ሀለሐመሠረ')}/",
                f"{a}ኛ.",
                f"{a}ኛ/",
                f"{r.choice('abcdef')})",
                f"{geez(a)}.",
            ],
            [30, 26, 8, 8, 5, 3, 5, 4, 2, 2, 2, 1],
        )[0]

    def heading(self):
        r = self.r
        n = r.choice(self.nums)
        w = (
            (TENS[n // 10] if n % 10 == 0 else "አሥራ " + ONES[n % 10] if n < 20 else TENS[n // 10] + " " + ONES[n % 10])
            if n > 9
            else ONES[n]
        )
        w = w if r.random() < 0.5 else w.replace("ሥ", "ስ").replace("ሦ", "ሶ")
        return r.choice(
            [
                f"አንቀጽ {w}",
                f"አንቀጽ {w}",
                f"አንቀጽ {n}",
                r.choice(self.heads),
                r.choice(self.heads),
                f"አንቀጽ {n}፡ {r.choice(self.heads)}",
                f"ክፍል {w}",
                f"{n}. {r.choice(self.heads)}",
                f"{r.choice(self.heads)} ({self.term()})",
            ]
        )

    def fact(self):
        """A law, an hour, a share, a sum or an abbreviation, as prose holds them."""
        r = self.r
        y, m = r.randint(1988, 2019), r.choice([0, 0, 15, 30, 30, 45, r.randint(1, 59)])
        c = r.choice(["፡", ":", ":", "."])
        h = lambda: f"{r.randint(1, 12)}{c}{r.choice([m, 0, 30]):02}"
        p = lambda: r.choice([str(r.randint(1, 100)), f"{r.randint(1, 30)}.{r.randint(1, 99)}"])
        return r.choices(
            [
                lambda: (
                    f"{r.choice(['አዋጅ', 'ደንብ', 'መመሪያ', 'በአዋጅ', 'በደንብ', 'የንግድ ሕግ', 'ውሳኔ'])} {r.choice(['ቁጥር', 'ቁጥር', 'ቁ.', 'ቁ'])} {r.randint(1, 1400)}/{r.choice([y, y, y % 100])}"
                    + r.choice(
                        [
                            "",
                            f" አንቀጽ {r.randint(1, 120)}",
                            f" አንቀጽ {r.randint(1, 90)}({r.randint(1, 9)})",
                            f" አንቀጽ {r.randint(1, 90)} ንዑስ አንቀጽ {r.randint(1, 9)}",
                        ]
                    )
                ),
                lambda: r.choice(
                    [
                        f"ከጠዋቱ {h()} ሰዓት",
                        f"ከ{h()} እስከ {h()} ሰዓት",
                        f"ከቀኑ {h()}",
                        f"{h()}-{h()}",
                        f"በ{h()} ሰዓት",
                        f"ከምሽቱ {h()} ሰዓት ጀምሮ",
                    ]
                ),
                lambda: r.choice(
                    [
                        f"{p()}%",
                        f"{p()}% ",
                        f"{p()} %",
                        f"{p()}%(በመቶ)",
                        f"{r.randint(1, 100)} በመቶ",
                        f"{r.randint(1, 30)}/100",
                    ]
                ),
                lambda: (
                    lambda n: r.choice(
                        [
                            f"ብር {n:,}/{words(n)}/",
                            f"ብር {n:,}/{words(n)} ብር/",
                            f"ብር {n:,}.00 ({words(n)} ብር)",
                            f"{n:,} ብር",
                        ]
                    )
                )(r.choice([10, 100, 500, 1000]) * r.randint(1, 95)),
                lambda: r.choice(self.cut) + r.choice(["", " " + self.prose(1, 2)]),
                lambda: f"{r.choice(MONTHS)} {r.randint(1, 30)} ቀን {y} ዓ.ም" + r.choice(["", "."]),
            ],
            [28, 20, 18, 14, 26, 6],
        )[0]().strip()

    def clause(self):
        """(text, whether it is a heading)"""
        r, k = self.r, self.r.random()
        if k < 0.2:
            return self.heading(), True
        out = (self.number() + r.choice(["", "", " ", " ", " "])) if k < 0.72 else ""
        mark = lambda: r.choice([" ", " ", " ", "፣ ", "፤ ", "፣"])
        for _ in range(r.randint(1, 2)):
            out += self.prose(1, 5) + mark() + self.fact() + mark()
        return (out + self.prose(1, 5) if r.random() < 0.75 else out.rstrip("፣፤ ")) + (
            self.stop() if r.random() < 0.6 else ""
        ), False

    def text(self, kind):
        r = self.r
        while True:
            t, head = (
                self.clause()
                if kind == "clause" or kind != "mixed" and r.random() < 0.35
                else (self.mixed(), False)
                if kind == "mixed" or r.random() < 0.6
                else (self.prose(4, 11) + self.stop(), False)
            )
            t = self.g.T.clean(t)
            if len(t) > 78:
                t = t[:78].rsplit(" ", 1)[0]
            if len(t) > 3 and (kind != "mixed" or re.search("[A-Za-z]", t)):
                return t, head

    # ---- how they are set
    def fonts(self, t):
        F, r, need = self.g.F, self.r, {c for c in t if not c.isascii()}
        for _ in range(20):
            p = r.choices(self.eth, self.often)[0]
            if {c for c in need if eth(c)} <= F.has[p]:
                break
        else:
            return None, None
        rest = {c for c in t if c != " " and not eth(c)}
        lat = [q for q in (self.sans if r.random() < 0.8 else self.lat) if rest <= F.has[q]]
        return p, r.choice(lat) if lat else None

    def set(self, t, pf, lf, look):
        """One typed line in a row of room: its ink, and where each letter stands (x0, x1)."""
        F = self.g.F
        size, gap, first, track, fat = look
        tall = lambda p, c: F.glyph(p, c)[0].shape[0] - 4
        big = max(20, int(EM * size * tall(pf, "ሀ") / tall(lf, "H")))
        runs, at, x = [], [], EM * 0.9
        f, q = F.font(pf, EM), F.font(lf, big)
        for i, c in enumerate(t):
            if c == " ":
                x += gap * (first if i < 8 and t[: i + 1].count(" ") == 1 and t[0].isdigit() else 1)
                at.append((x, x))
                continue
            e = eth(c)
            n = (f if e else q).getlength(c)
            x += (
                EM * 0.08 if c in "፣፤" and i and t[i - 1].isascii() else 0
            )  # a typist's comma stands a little off a Latin word
            if runs and runs[-1][0] == e and not track and t[i - 1] != " " and not (c in "፣፤" and t[i - 1].isascii()):
                runs[-1][2] += c
            else:
                runs.append([e, x, c])
            at.append((x, x + n))
            x += n + track
        im = Image.new("L", (int(x + EM * 0.9), 2 * EM))
        d = ImageDraw.Draw(im)
        for e, u, s in runs:
            d.text((u, EM * 1.5), s, 255, font=f if e else q, anchor="ls", stroke_width=fat)
        return np.asarray(im, np.float32) / 255, at

    def look(self, head=False):
        r = self.r
        return (
            r.uniform(0.86, 1.12),
            EM * r.choice([0.3, 0.4, 0.5, 0.6, 0.75, 1.0]) * r.uniform(0.85, 1.15),
            r.choice([1, 1, 1.6, 2.4]),
            r.choice([0, 0, 0, 0, r.uniform(1, 5)]),
            r.choice([1, 1, 2, 0]) if head else r.choice([0, 0, 0, 0, 1]),
        )

    def line(self):
        r, g = self.r, self.g
        while True:
            self.kind = self.only or r.choices(list(KINDS), list(KINDS.values()))[0]
            t, head = self.text(self.kind)
            pf, lf = self.fonts(t)
            if pf is None or lf is None:
                continue
            look = self.look(head)
            a, at = self.set(t, pf, lf, look)
            W = a.shape[1]
            top = BASE - int(EM * 1.5)
            ink, frame = np.zeros((HIGH, W), np.float32), np.zeros((HIGH, W), np.float32)
            ink[top : top + a.shape[0]] = a
            if (
                head and r.random() < 0.75 or not head and r.random() < 0.06
            ):  # the rule under a heading, or under a name inside the line
                y = BASE + int(EM * r.uniform(0.14, 0.3))
                x0, x1 = (EM * 0.9, W - EM * 0.9) if head else sorted((r.uniform(0, W), r.uniform(0, W)))
                cv2.line(frame, (int(x0), y), (int(x1), y), r.uniform(0.7, 1.3), r.choice([2, 3, 4]))
            lifted = self.kind == "lifted"
            near = lifted or r.random() < 0.45
            if near:
                self.beside(frame, pf, lf, look, r.uniform(1.4, 1.8) if lifted else r.uniform(1.4, 1.9))
            if self.kind == "marked" and not self.mark(frame, ink, at):
                continue
            if lifted:
                ink, frame = self.lift(ink, frame)
            g.frame, g.src, g.after = frame, g.PRINT, self.camera(lifted)
            return ink, t, False

    def beside(self, frame, pf, lf, look, pitch):
        """The lines above and below, in the same type. They are not part of what the line says."""
        r, W = self.r, frame.shape[1]
        for s in (-1, 1):
            if r.random() < 0.12:
                continue
            t = self.g.T.clean(self.prose(4, 9) if r.random() < 0.7 else self.mixed())
            if not all(c == " " or c in self.g.F.has[pf if eth(c) else lf] for c in t):
                continue
            a, _ = self.set(t, pf, lf, look)
            y = BASE + int(s * pitch * EM * 0.95) - int(EM * 1.5)
            n = min(W, a.shape[1])
            u, v = max(0, y), min(HIGH, y + a.shape[0])
            z = frame[u:v, :n]
            np.maximum(z, a[u - y : v - y, :n] * 1.25, out=z)

    def lift(self, ink, frame):
        """The sheet bends: a dip somewhere, a climb towards one edge, by up to a line's height. The neighbours go along."""
        r, H, W = self.r, *ink.shape
        x = np.linspace(0, 1, W, dtype=np.float32)
        k = min(1.0, W / (9 * EM))
        c, w = r.uniform(0.1, 0.9), r.uniform(0.12, 0.35)
        d = r.choice([-1, 1, 1]) * r.uniform(0.05, 0.5) * np.exp(-(((x - c) / w) ** 2)) - r.uniform(
            0.05, 0.75
        ) * np.clip((x - r.uniform(0.2, 0.7)) / 0.6, 0, 1) ** r.uniform(1.2, 2.2)
        if r.random() < 0.4:
            d = d[::-1].copy()
        d = (d - d.mean()) * EM * k
        X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        Y = Y - d[None].astype(np.float32)
        out = cv2.remap(np.dstack([ink, frame]), X, Y, cv2.INTER_LINEAR)
        return out[..., 0], out[..., 1]

    def camera(self, lifted):
        """What the phone does to the grey picture of this line: focus that goes towards one end, light that falls off, grey paper."""
        r, rng = self.r, self.rng
        soft = r.uniform(1.2, 4.2) if lifted else r.choice([0, 0, r.uniform(0.5, 2.6)])
        c, w, turn = r.uniform(0.35, 1.0), r.uniform(0.1, 0.4), r.random() < 0.5
        dim = r.uniform(0.6, 0.95) if lifted or r.random() < 0.5 else 1.0
        fall, at, pace = (
            r.uniform(0.05, 0.4) if lifted or r.random() < 0.35 else 0.0,
            r.uniform(0.1, 0.9),
            r.uniform(2, 14),
        )
        back, wash = r.random() < 0.5, r.uniform(0, 0.28) if lifted or r.random() < 0.3 else 0.0

        def f(g):
            H, W = g.shape
            x = np.linspace(0, 1, W, dtype=np.float32)
            x = x[::-1] if turn else x
            if soft:  # sharp, half soft and soft, mixed along the line
                k = np.clip((x - c + w) / w, 0, 1)[None] if lifted or soft < 1.5 else np.full((1, W), 0.8, np.float32)
                a, b = cv2.GaussianBlur(g, (0, 0), soft * 0.5), cv2.GaussianBlur(g, (0, 0), soft)
                g = np.where(k < 0.5, g * (1 - 2 * k) + a * 2 * k, a * (2 - 2 * k) + b * (2 * k - 1))
            if wash:
                g = g + (np.median(g) - g) * wash  # veiled ink
            if fall:
                g = g * (1 - fall * step(((1 - x if back else x) - at) * pace))[None]
            return (g * dim + (noise(rng, H, W, 3 * EM) * 3 if lifted else 0)).astype(np.float32)

        return f

    # ---- the last word on a label
    LEAST, INSIDE = 0.5, 0.85

    def worst(self, x, clean, b, s):
        """How well the worst single letter of the finished crop still shows. Gen's seen() looks at a word's length at a time and lets it
        pass from .35 on, so one letter under the rim of a stamp stays in the label; here each stretch is .6 of the height."""
        c = crop_line(
            (255 - clean * 255).astype(np.uint8), [v / s for v in b], height=x.shape[0], max_width=1600, dark=False
        )
        c = cv2.resize(c, (x.shape[1], x.shape[0])) if c.shape != x.shape else c
        u, v = (cv2.GaussianBlur(a, (0, 0), 1) for a in (x, c))
        u, v = u - cv2.blur(u, (65, 65)), v - cv2.blur(v, (65, 65))
        f = lambda a: np.convolve(a.sum(0), np.ones(19), "same")
        uv, uu, vv = f(u * v), f(u * u), f(v * v)
        if vv.max() <= 0:
            return 0.0
        m = vv > 0.5 * np.median(vv[vv > 0.05 * vv.max()])
        return float((uv / (np.sqrt(np.maximum(uu * vv, 0)) + 1e-6))[m].min())

    def inside(self, c, b):
        """The least share of any letter's ink that the crop of box b takes in: of every stretch half a line high, and of every loose piece, a
        point or a comma's bar too. A clean copy cut in the same place agrees with a cut letter, so worst() cannot see this."""
        h = b[3] - b[1]
        y0, y1, x0, x1 = (
            int(np.floor(b[1] - PAD_Y * h)),
            int(np.ceil(b[3] + PAD_Y * h)),
            int(np.floor(b[0] - PAD_X * h)),
            int(np.ceil(b[2] + PAD_X * h)),
        )
        c = np.where(c > 0.1, c, 0).astype(np.float32)
        q = np.zeros_like(c)
        u, v, i, j = max(0, y0), max(0, y1), max(0, x0), max(0, x1)
        q[u:v, i:j] = c[u:v, i:j]
        w = max(3, int(0.5 * h))
        f = lambda a: np.convolve(a.sum(0), np.ones(w), "same")
        A, B = f(c), f(q)
        if A.max() <= 0:
            return 0.0
        m = A > 0.5 * np.median(A[A > 0.05 * A.max()])
        n, lab = cv2.connectedComponents((c > 0.3).astype(np.uint8))
        A2, B2 = (np.bincount(lab.ravel(), a.ravel(), n)[1:] for a in (c, q))
        k = A2 > 0.003 * h * h
        return min(float((B / np.maximum(A, 1e-6))[m].min()), float((B2[k] / A2[k]).min()) if k.any() else 1.0)

    def small(self, clean, shape):
        return np.clip(cv2.resize(clean.astype(np.float32), shape[::-1], interpolation=cv2.INTER_AREA), 0, 1)

    def whole(self, x, clean, b, s, shape):
        """Of the crop as it was cut: does it hold every letter, and does each one show?"""
        return self.worst(x, clean, b, s) >= self.LEAST and self.inside(self.small(clean, shape), b) >= self.INSIDE

    def kept(self, y, clean, z, shape):
        """The same of the crop y that straight() made with box z: its path can run off a bowed line and slice a word away, and its lower box
        has less margin at both ends. The clean words go the same way, by the map that straight() left behind."""
        X, Y = straight.LAST[0]
        c = cv2.remap(self.small(clean, shape), X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return self.inside(c, z) >= self.INSIDE and self.worst(y, c, z, 1.0) >= self.LEAST

    # ---- what lies across them
    def mark(self, frame, ink, at):
        """A stamp, a signature or a stain over part of the line. False when it would hide a letter."""
        r, rng = self.r, self.rng
        H, W = frame.shape
        k = r.random()
        x, h = r.uniform(0.08, 0.95) * W, EM
        if k < 0.5:
            m = self.seal(H, W, x, BASE - h * 0.4 + r.uniform(-1.9, 1.9) * h, h * r.uniform(1.7, 3.2)) * r.uniform(
                0.45, 0.95
            )
        elif k < 0.8:
            n = r.randint(6, 11)
            s = h * r.uniform(1.0, 1.7)
            t = np.linspace(0, 1, n)
            q = np.stack(
                [
                    x + (t - 0.5) * s * 2.4 + rng.normal(0, 0.25, n) * s,
                    BASE - h * 0.4 + r.uniform(-1.4, 1.4) * h + rng.normal(0, 0.8, n) * s,
                ],
                1,
            )  # loops of a pen
            u = np.linspace(0, n - 1, n * 12)
            q = cv2.blur(np.stack([np.interp(u, np.arange(n), q[:, i]) for i in (0, 1)], 1).astype(np.float32), (1, 9))
            m = np.zeros((H, W), np.uint8)
            cv2.polylines(m, [np.round(q * 8).astype(np.int32)], False, 255, r.choice([2, 2, 3, 4]), cv2.LINE_AA, 3)
            m = m.astype(np.float32) / 255 * r.uniform(0.6, 1.15)
        else:  # tea or damp: a tint with a darker rim
            X, Y = np.arange(W, dtype=np.float32)[None], np.arange(H, dtype=np.float32)[:, None]
            R = h * r.uniform(1.6, 5)
            q = (
                np.sqrt(((X - x) / r.uniform(0.7, 1.6)) ** 2 + (Y - BASE - r.uniform(-2, 2) * h) ** 2)
                + noise(rng, H, W, h * 1.1) * h * 0.35
            )
            w = h * r.uniform(0.05, 0.2)
            m = r.uniform(0.12, 0.4) * step((R - q) / w) + r.uniform(0.05, 0.35) * np.exp(-(((q - R) / w) ** 2))
        z = slice(BASE - int(0.85 * h), BASE + int(0.25 * h))
        hit = [(ink[z, int(a) : int(b) + 1], m[z, int(a) : int(b) + 1]) for a, b in at if b > a]
        if not hit or max(float(q.mean()) for _, q in hit) < 0.04:
            return False  # it must cross the line
        for a, q in hit:  # and each letter must stand out from it, taken by itself
            if q.mean() < 0.02:
                continue
            c = a + (1 - a) * np.minimum(1, q * 0.8)
            a, c = a - a.mean(), c - c.mean()
            if (a * c).sum() < 0.72 * np.sqrt((a * a).sum() * (c * c).sum()):
                return False
        np.maximum(frame, m, out=frame)
        return True

    def seal(self, H, W, x, y, R):
        """A round office stamp: two rings, words round the rim, a star, ink that did not take everywhere."""
        r, F = self.r, self.g.F
        n = int(2 * R + 12)
        c = n / 2
        m = np.zeros((n, n), np.uint8)
        t = r.choice([2, 3, 3, 4])
        for q in (1.0, r.uniform(0.93, 0.96), r.uniform(0.52, 0.62)):
            cv2.circle(m, (int(c), int(c)), int(R * q), 255, t if q == 1.0 else max(1, t - 1), cv2.LINE_AA)
        s = np.array(
            [
                [
                    c + R * 0.4 * (1 if i % 2 else 0.45) * np.cos(i * np.pi / 6 + 0.3),
                    c + R * 0.4 * (1 if i % 2 else 0.45) * np.sin(i * np.pi / 6 + 0.3),
                ]
                for i in range(12)
            ]
        )
        cv2.polylines(m, [np.round(s).astype(np.int32)], True, 255, 2, cv2.LINE_AA)
        font, size, a = r.choice(self.eth), R * 0.24, r.uniform(0, 6.28)
        for words_, p in ((SEAL, font), (OFFICE, r.choice(self.sans))):
            for ch in " ".join(r.sample(words_, 2)) + " * ":
                if ch != " " and ch in F.has[p]:
                    q, *_ = F.glyph(p, ch)
                    k = size / EM
                    M = cv2.getRotationMatrix2D((q.shape[1] / 2, q.shape[0] / 2), -np.degrees(a) - 90, k)
                    M[:, 2] += (c + R * 0.77 * np.cos(a) - q.shape[1] / 2, c + R * 0.77 * np.sin(a) - q.shape[0] / 2)
                    np.maximum(m, (cv2.warpAffine(q, M, (n, n)) * 255).astype(np.uint8), out=m)
                a += size * (0.62 if ch.isascii() else 0.82) / (R * 0.77)
            a += 0.25
        m = m.astype(np.float32) / 255 * np.clip(0.75 + noise(self.rng, n, n, R * 0.35) * 0.35, 0.05, 1)
        out = np.zeros((H, W), np.float32)
        x0, y0 = int(x - c), int(y - c)
        u, v, i, j = max(0, y0), min(H, y0 + n), max(0, x0), min(W, x0 + n)
        if u < v and i < j:
            out[u:v, i:j] = m[u - y0 : v - y0, i - x0 : j - x0]
        return out
