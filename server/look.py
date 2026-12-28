"""Helper: opens a new file for the first time. Says how many pages it has and draws each as it was handed in.

look.py CODE FOLDER       lines of JSON on stdout: {count, kind} {given: n} ... {done} or {refused: words for the person}
"""

import json
import os
import sys

import fence
import limits
from config import NICE, PAGES, PIXELS, READ_PIXELS, SIDE

BIG = "This picture is too large to open. Save it smaller and try again."
NOT = "This file is not a picture or a PDF."


def kind(head):
    """By its first bytes, never by its name. What is not on this list is not handed to any library."""
    if b"%PDF-" in head:
        return "pdf"
    if (
        head[:3] == b"\xff\xd8\xff"
        or head[:8] == b"\x89PNG\r\n\x1a\n"
        or head[:4] in (b"II*\0", b"MM\0*", b"GIF8")
        or head[:2] == b"BM"
        or head[:4] == b"RIFF"
        and head[8:12] == b"WEBP"
    ):
        return "picture"
    if head[4:8] == b"ftyp" and head[8:12] in (b"heic", b"heix", b"mif1", b"msf1", b"hevc", b"heim"):
        return "heic"
    return ""


def small(im, side=SIDE):
    import cv2

    h, w = im.shape[:2]
    k = min(1, side / max(h, w))
    return cv2.resize(im, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA) if k < 1 else im


def write(d, name, im):
    """Written beside and moved: a picture is whole or not there."""
    import cv2

    ok, b = cv2.imencode(".jpg", small(im), [cv2.IMWRITE_JPEG_QUALITY, 88])
    with open(f"{d}/{name}.new", "wb") as f:
        f.write(b.tobytes())
    os.replace(f"{d}/{name}.new", f"{d}/{name}")


def main(code, d, say):
    f = f"{d}/file"
    k = kind(open(f, "rb").read(1024))
    sys.path.insert(0, code)
    import doc

    if not k:
        raise doc.Refused(NOT)
    if k == "pdf":
        import numpy as np

        p = doc.Engine.open(f)
        n = len(p)
        if n > PAGES:
            raise doc.Refused(f"This PDF has {n} pages. {PAGES} is the most one paper may have.")
        size = []
        for i in range(n):
            try:
                size.append([round(v, 2) for v in p[i].get_size()])
            except Exception:
                size.append([595, 842])
        say(count=n, kind="pdf", points=size)
        for i, (w, h) in enumerate(size, 1):
            try:
                im = np.ascontiguousarray(p[i - 1].render(scale=min(200 / 72, SIDE / max(w, h, 1))).to_numpy()[..., :3])
            except Exception as e:
                say(log=limits.where(e))
                continue  # this page has no picture; the reader says what is wrong with it
            write(d, f"given-{i}.jpg", im)
            say(given=i)
        return
    from PIL import Image, ImageOps

    n, points = 1, None
    if k == "picture":
        Image.MAX_IMAGE_PIXELS = None
        try:
            im = Image.open(f)
            w, h = im.size
            many = im.format == "TIFF"
            n = getattr(im, "n_frames", 1) if many else 1
        except Exception:
            raise doc.Refused("This picture is damaged and could not be opened.")
        if n > PAGES:
            raise doc.Refused(f"This file has {n} pages. {PAGES} is the most one paper may have.")
        if many:
            for i in range(n):
                im.seek(i)
                if im.size[0] * im.size[1] > READ_PIXELS:
                    raise doc.Refused(BIG)
        elif w * h > PIXELS:
            raise doc.Refused(BIG)
        dpi = im.info.get("dpi", (0, 0))[0]
        if 100 <= dpi <= 1200:
            points = [
                [round(float(x) * 72 / float(dpi), 2) for x in im.size]
            ] * n  # a scanner says how large the sheet was; a phone does not know
        if not many and w * h > READ_PIXELS:
            try:
                r = (READ_PIXELS / (w * h)) ** 0.5
                im.draft("RGB", (int(w * r), int(h * r)))
                im = ImageOps.exif_transpose(im)
                if im.mode != "RGB":
                    im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im.convert("RGBA")).convert("RGB")
                r = min(1, (READ_PIXELS / (im.size[0] * im.size[1])) ** 0.5)
                im = (
                    im.resize((int(im.size[0] * r), int(im.size[1] * r)), Image.Resampling.LANCZOS, reducing_gap=2)
                    if r < 1
                    else im
                )
                im.save(f"{d}/less.new", "JPEG", quality=95)
                os.replace(f"{d}/less.new", f"{d}/less")
            except (OSError, ValueError, SyntaxError):
                raise doc.Refused("This picture is damaged and could not be opened.")
        im.close()
    say(count=n, kind="picture", points=points)
    for i, im in enumerate(doc.pictures(f"{d}/less" if os.path.exists(f"{d}/less") else f), 1):
        if im.shape[0] * im.shape[1] > PIXELS:
            raise doc.Refused(BIG)
        write(d, f"given-{i}.jpg", im)
        say(given=i)


if __name__ == "__main__":
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)  # only our own lines go to the app

    def say(**k):
        out.write(json.dumps(k, ensure_ascii=False) + "\n")
        out.flush()

    limits.bound(3, NICE)
    fence.close([sys.argv[1]], [sys.argv[2]])
    os.environ["MAGICK_TEMPORARY_PATH"] = sys.argv[2]
    try:
        try:
            main(sys.argv[1], sys.argv[2], say)
            say(done=True)
        except MemoryError:
            say(refused=BIG)
        except Exception as e:
            if type(e).__name__ == "Refused":
                say(refused=str(e))
            else:
                say(log=limits.where(e), refused="This file could not be opened.")
    except BrokenPipeError:
        pass
