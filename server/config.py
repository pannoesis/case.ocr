"""Every setting of the app, in one place."""

import os
from pathlib import Path

NAME = "CaseOCR"  # the working name; the page asks for it (/api/me), the downloads do not carry it
SERVER = Path(__file__).resolve().parent
APP = SERVER.parent
E = os.environ.get  # the tests set these; start.sh does not
KEEP = Path(E("OCR_KEEP", APP / "keep"))  # papers and devices: private to this user
READER = Path(E("OCR_READER", APP / "reader.conf"))
PAGE = Path(E("OCR_PAGE", APP / "web"))  # the web page itself: plain files
PORT = int(E("OCR_PORT", 5070))
PUBLIC = E("OCR_PUBLIC", "documents.example.com")

FILE = int(E("OCR_FILE", 95 << 20))  # bytes of one file; Cloudflare takes 100 MB
PAGES = int(E("OCR_PAGES", 200))  # pages of one paper
WAITING = int(E("OCR_WAITING", 40))  # papers that wait to be read
PAPERS = 1000  # papers kept
LOG = int(E("OCR_LOG", 5_000_000))  # bytes of the log before it is turned over
FREE = int(E("OCR_FREE", 3 << 30))  # bytes that stay free on the disk
PIXELS = 120_000_000  # of a picture; a phone makes up to 108
READ_PIXELS = 40_000_000  # a larger one is read from a smaller copy, or it would take gigabytes
SIDE = 3000  # longest side of a page picture we keep

THREADS = 2
NICE = 15
PAGE_TIME = int(E("OCR_PAGE_TIME", 300))  # seconds for one page before we give it up
LOAD_TIME = int(E("OCR_LOAD_TIME", 180))
LOOK_TIME = int(E("OCR_LOOK_TIME", 60))  # seconds without a new page while a file is opened

OPEN = (
    E("OCR_OPEN") == "1"
)  # anyone may try the app, each in a space of their own; without it only devices that were let in
VISIT_FILE = int(E("OCR_VISIT_FILE", 20 << 20))  # what a visitor may bring: bytes of one file,
VISIT_PAGES = int(E("OCR_VISIT_PAGES", 10))  # pages of one paper,
VISIT_PAPERS = int(E("OCR_VISIT_PAPERS", 20))  # papers at a time,
VISIT_WAITING = int(E("OCR_VISIT_WAITING", 4))  # and of these, not read yet
VISIT_ALL = int(E("OCR_VISIT_ALL", 500))  # papers of all visitors together
VISIT_LIFE = int(E("OCR_VISIT_LIFE", 86400))  # seconds until a visitor's paper is deleted
SAMPLES = Path(E("OCR_SAMPLES", APP / "samples"))  # papers already read, for a first look

CODE_LIFE = int(E("OCR_CODE_LIFE", 600))  # seconds a code on a new device is good for
UNUSED = 90 * 86400  # a device not used this long is out
