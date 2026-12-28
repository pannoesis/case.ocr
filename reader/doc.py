#!/usr/bin/env python3
"""Any Amharic paper in, clean text out: photos, scans and PDFs, on this computer only.

doc.py FILE... --out DIR [--models DIR]        DIR/<name>.md .txt .json .html .docx

--published     read as Indra is published, without the Amharic reader and without the paper layout
--threads N     processor threads (4)
--pages N       at most N pages of each file
--formats LIST  of md,txt,json,html,docx (all)
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np
import level

HERE = Path(__file__).resolve().parent
MODELS = os.environ.get("AMHARIC_MODELS", str(HERE.parent / "models"))
MAX_PIXELS = 220_000_000
READER = ("rec_ethiopic.onnx", "gate_ethiopic.onnx", "ethiopic.json")


class Refused(Exception):
    """A file that is no paper we can open; the words are for the person."""


def color(im):
    """A PIL picture as BGR on white paper, turned the way the phone was held."""
    from PIL import Image, ImageOps

    im = ImageOps.exif_transpose(im)
    if im.mode in ("I;16", "I", "F"):
        a = np.asarray(im).astype(np.float32)
        im = Image.fromarray(np.clip((a - a.min()) * 255 / max(np.ptp(a), 1), 0, 255).astype(np.uint8))
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
    return np.ascontiguousarray(np.asarray(im.convert("RGB"))[..., ::-1])


def pictures(path):
    """Every picture in an image file."""
    from PIL import Image, ImageSequence, UnidentifiedImageError

    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    head = open(path, "rb").read(16)
    if head[4:8] == b"ftyp" and head[8:12] in (
        b"heic",
        b"heix",
        b"mif1",
        b"msf1",
        b"hevc",
        b"heim",
    ):  # an iPhone photo; this Python has no reader for it, ImageMagick has
        q = subprocess.run(["convert", f"heic:{path}[0]", "-auto-orient", "png:-"], capture_output=True, timeout=60)
        a = (
            cv2.imdecode(np.frombuffer(q.stdout, np.uint8), cv2.IMREAD_COLOR)
            if q.returncode == 0 and q.stdout
            else None
        )
        if a is None:
            raise Refused("This iPhone photo (HEIC) could not be opened. Save it as JPEG and try again.")
        yield a
        return
    try:
        im = Image.open(path)
        if im.size[0] * im.size[1] > MAX_PIXELS:
            raise Refused("This picture is too large to open.")
        for f in (
            ImageSequence.Iterator(im) if getattr(im, "n_frames", 1) > 1 and im.format in ("TIFF", "MPO") else [im]
        ):
            yield color(f)
            if im.format == "MPO":
                return  # its other pictures are the same scene again
    except (UnidentifiedImageError, Image.DecompressionBombError):
        raise Refused("This file is not a picture or a PDF.")
    except (OSError, SyntaxError, ValueError) as e:
        raise Refused(f"This picture is damaged and could not be opened ({type(e).__name__}).")


class Engine:
    """The loaded readers, and which ones they are. A changed folder is loaded again before the next page."""

    def __init__(self, models=MODELS, threads=4):
        self.dir, self.threads, self.ocr, self.mark = str(models), threads, None, None

    def stamp(self):
        return tuple(
            (f, os.stat(f"{self.dir}/{f}").st_mtime_ns, os.stat(f"{self.dir}/{f}").st_size)
            for f in READER
            if os.path.exists(f"{self.dir}/{f}")
        )

    def load(self):
        m = self.stamp()
        if self.ocr is None or m != self.mark:
            from reading import Reader

            old = self.ocr
            try:
                self.ocr, self.mark = Reader(self.dir, threads=self.threads), m
            except Exception:  # half-copied: go on with the one that works
                if old is None:
                    raise
                self.ocr = old
            else:
                self.now()
        return self.ocr

    def version(self):
        f = f"{self.dir}/rec_ethiopic.onnx"
        if not os.path.exists(f):
            return dict(name="none", id="", made="", note="no Amharic reader in this folder; Indra as published")
        try:
            j = json.load(open(f"{self.dir}/ethiopic.json"))
        except ValueError:
            j = {}
        return dict(
            name=j.get("name") or Path(self.dir).resolve().name,
            id=hashlib.sha256(open(f, "rb").read()).hexdigest()[:8],
            made=time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(f))),
            note="",
        )

    def now(self):
        """Which reader the next page will be read with."""
        m = self.stamp()
        if m != getattr(self, "named", None):
            self.named, self.name = m, self.version()
        return self.name

    # ---- pages
    def pages(self, path, amharic=True, only=None, limit=0):
        """Yields (page result, picture as shown) for every page of a file; only: just this page, counted from 1."""
        path = Path(path)
        if not path.is_file():
            raise Refused("There is no such file.")
        if not path.stat().st_size:
            raise Refused("This file is empty.")
        with open(path, "rb") as f:
            pdf = b"%PDF-" in f.read(1024)
        if pdf:
            yield from self.pdf(path, amharic, only, limit)
            return
        for i, im in enumerate(pictures(path), 1):
            if limit and i > limit:
                return
            if only is None or only == i:
                yield self.one(i, im, amharic)

    def count(self, path):
        with open(path, "rb") as f:
            pdf = b"%PDF-" in f.read(1024)
        if pdf:
            d = self.open(path)
            try:
                return len(d)
            finally:
                d.close()
        from PIL import Image

        try:
            im = Image.open(path)
            return im.n_frames if im.format == "TIFF" else 1
        except Exception:
            return 1

    @staticmethod
    def open(path):
        import pypdfium2 as pdfium

        try:
            d = pdfium.PdfDocument(str(path))
        except pdfium.PdfiumError as e:
            raise Refused(
                "This PDF is locked with a password."
                if "password" in str(e).lower()
                else "This PDF is damaged and could not be opened."
            )
        if not len(d):
            raise Refused("This PDF has no pages.")
        return d

    def one(self, n, im, amharic, turn=True):
        """One picture. Its own trouble stays its own: the other pages go on."""
        import paper

        try:
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            if min(g.shape) < 24:
                return done(n, None, message="This picture is too small to hold writing."), im
            r = paper.page(self.load(), g, amharic, turn)
            h, w = r["picture"].shape
            v = (
                cv2.warpPerspective(im, r["M"], (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                if not np.allclose(r["M"], np.eye(3)) or (h, w) != g.shape
                else im
            )
            v = level.draw(r.get("up"), v)
            return done(n, r, self.name), v
        except Refused:
            raise
        except Exception as e:
            return done(n, None, message=f"This page could not be read ({type(e).__name__}: {e})."), im

    def pdf(self, path, amharic, only, limit):
        from indra_ocr.document import Converter
        import paper

        d = self.open(path)
        try:
            for i in range(len(d)):
                if limit and i >= limit:
                    return
                if only is not None and only != i + 1:
                    continue
                ocr = self.load()
                c = Converter(Hook(ocr, amharic))
                t = time.perf_counter()
                try:
                    p = c.pdf_page(str(path), d, i)
                    s = c.page_scale(d[i])
                    im = np.ascontiguousarray(d[i].render(scale=s).to_numpy()[..., :3])
                    got = c.ocr.got
                    if got is not None:
                        h, w = got["picture"].shape
                        v = cv2.warpPerspective(im, got["M"], (w, h), borderMode=cv2.BORDER_REPLICATE)
                        yield done(i + 1, got, self.name), level.draw(got.get("up"), v)
                        continue
                    if amharic and old_font(" ".join(l.text for l in p.lines)):
                        q = paper.page(ocr, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
                        if q["way"] == "papers":
                            h, w = q["picture"].shape
                            yield (
                                done(i + 1, q, self.name),
                                level.draw(
                                    q.get("up"),
                                    cv2.warpPerspective(im, q["M"], (w, h), borderMode=cv2.BORDER_REPLICATE),
                                ),
                            )
                            continue
                    if p.rotation:
                        im = np.ascontiguousarray(np.rot90(im, -(p.rotation // 90)))
                    b = paper.exact(ocr, p) if amharic else None
                    r = dict(
                        way="papers" if b else "indra",
                        blocks=b or paper.theirs(p),
                        picture=im[..., 0],
                        turn=p.rotation,
                        skew=0,
                        cut=False,
                        cleaned=[],
                        seconds=time.perf_counter() - t,
                        markdown=p.markdown,
                    )
                    r["own text"] = True
                    yield done(i + 1, r, self.name), im
                except Exception as e:
                    yield (
                        done(i + 1, None, message=f"This page could not be read ({type(e).__name__}: {e})."),
                        np.full((400, 300, 3), 255, np.uint8),
                    )
        finally:
            d.close()


# Old Ethiopian PDFs keep Amharic as Latin letters and signs that only their own font draws as Fidel: "WKLÂ m«yqEÃ".
OLD = re.compile(
    r"[A-Za-z][«»¶µ¤¥§¢£©®™¬±¼½¾¿¡¦¨¯°²³´¸¹º†‡‰Ÿ]+[A-Za-zÀ-ÿ]|[«»¶µ¤¥§¢£¬±¼½¾¿¡¦¨¯²³´¸¹†‡‰Ÿ]{1,2}[A-Za-z]{2}"
)


def old_font(t):
    w = t.split()
    return sum(bool(OLD.search(x)) for x in w) >= max(4, 0.02 * len(w))


class Hook:
    """Stands where Indra's converter expects its reader, so a PDF page without sound text comes to our page()."""

    def __init__(self, ocr, amharic):
        self._o, self._a, self.got = ocr, amharic, None

    def __getattr__(self, k):
        return getattr(self._o, k)

    def __call__(self, gray, turn=True):
        import paper
        from indra_ocr.pipeline import Page

        self.got = paper.page(self._o, gray, self._a, turn)
        return Page([], {})


def done(n, r, reader=None, message=""):
    """One page as JSON. status: read, doubtful (most words are unsure), empty, failed."""
    if r is None:
        return dict(
            n=n, status="failed", message=message, blocks=[], width=0, height=0, words=0, unsure=0, unread=0, sure=0
        )
    from paper import UNSURE, runs

    R = [x for b in r["blocks"] for x in runs(b)]
    w = [c for x in R for t, c in x["words"] if any(q.isalnum() for q in t)]
    bad = sum(c < UNSURE for c in w)
    un = sum(x["unread"] for x in R)
    st = "read"
    if not w:
        st, message = (
            "empty",
            "Writing was found on this page, but none of it could be read."
            if un
            else "Nothing written was found on this page.",
        )
    elif bad > 0.5 * len(w) or un > 2 * len(w):
        st, message = "doubtful", "Most of this page is unsure. A closer, sharper or brighter photo would help."
    h, v = r["picture"].shape
    return dict(
        n=n,
        status=st,
        message=message,
        width=int(v),
        height=int(h),
        words=len(w),
        unsure=int(bad),
        unread=int(un),
        sure=round(100 * (1 - bad / len(w))) if w else 0,
        way=r["way"],
        own_text=bool(r.get("own text")),
        turned=r["turn"],
        levelled=r["skew"],
        cut_out=bool(r["cut"]),
        cleaned=r["cleaned"],
        seconds=round(r["seconds"], 1),
        reader=reader,
        blocks=r["blocks"],
    )


def save(pages, stem, out, formats, title, marks=True):
    import write

    p = [{**q, "status": "read"} if q["status"] == "doubtful" else q for q in pages]
    made = []
    for f in formats:
        body = dict(
            md=lambda: write.markdown(p, marks),
            txt=lambda: write.text(p, marks),
            html=lambda: write.html_page(p, title, marks),
            docx=lambda: write.docx(p, title, marks),
            json=lambda: json.dumps(dict(file=title, pages=pages), ensure_ascii=False, indent=1),
        )[f]()
        q = Path(out) / f"{stem}.{f}"
        q.write_bytes(body if isinstance(body, bytes) else body.encode())
        made.append(str(q))
    return made


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("files", nargs="+")
    a.add_argument("--models", default=MODELS)
    a.add_argument("--out", required=True)
    a.add_argument("--published", action="store_true")
    a.add_argument("--threads", type=int, default=4)
    a.add_argument("--pages", type=int, default=0)
    a.add_argument("--formats", default="md,txt,json,html,docx")
    a.add_argument("--no-marks", action="store_true")
    a = a.parse_args()
    os.makedirs(a.out, exist_ok=True)
    e, used, bad = Engine(a.models, a.threads), set(), 0
    for f in a.files:
        stem = Path(f).stem
        k = 2
        while stem in used:
            stem = f"{Path(f).stem}-{k}"
            k += 1
        used.add(stem)
        P = []
        try:
            for p, _ in e.pages(f, not a.published, limit=a.pages):
                P.append(p)
                print(
                    f"{f} page {p['n']}: {p['status']}, {p['words']} words, {p['unsure']} unsure, {p['unread']} unread pieces, {p.get('seconds', 0)} s {p['message']}",
                    flush=True,
                )
        except (Refused, OSError) as x:
            print(f"{f}: {x}", file=sys.stderr)
            bad += 1
            continue
        print("  ", *save(P, stem, a.out, a.formats.split(","), Path(f).name, not a.no_marks))
    if e.ocr is not None:
        print("reader:", e.name)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
