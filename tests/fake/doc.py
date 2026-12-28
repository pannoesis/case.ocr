"""A stand-in for the reader: opens files with the real reader's own code, but reads nothing. The width of a picture says how it behaves."""

import importlib.util, json, os, sys, time

REAL = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reader"))
s = importlib.util.spec_from_file_location("real_doc", REAL + "/doc.py")
real = importlib.util.module_from_spec(s)
s.loader.exec_module(real)
sys.path.remove(REAL)
Refused, pictures = real.Refused, real.pictures
CRASH, HANG, SLOW, ODD = 333, 334, 336, 338
W = lambda t, c: [t, c]


def run(x, y, *w):
    return dict(
        text=" ".join(a for a, _ in w),
        box=[x, y, x + 60.0 * len(w), y + 16.0],
        conf=min([c for _, c in w], default=0),
        eth=True,
        words=[list(v) for v in w],
        unread=not w,
    )


BLOCKS = lambda: [
    dict(type="heading", box=[40, 10, 160, 26], runs=[run(40, 10, W("ደረሰኝ", 0.99), W("Receipt", 0.98))]),
    dict(
        type="field",
        box=[10, 40, 200, 56],
        number=[],
        label=[run(10, 40, W("ስም፡", 0.99))],
        second=[],
        answer=[run(80, 40, W("አበበ", 0.6), W("ከበደ", 0.95))],
        options=[],
        blank=False,
        unclear=False,
        sign=False,
    ),
    dict(
        type="field",
        box=[10, 60, 200, 76],
        number=[],
        label=[run(10, 60, W("ጾታ", 0.99))],
        second=[],
        answer=[],
        options=[
            dict(runs=[run(90, 60, W("ወንድ", 0.99))], on=True, box=[75, 60, 88, 76]),
            dict(runs=[run(170, 60, W("ሴት", 0.99))], on=None, box=[155, 60, 168, 76]),
        ],
        blank=False,
        unclear=False,
        sign=False,
    ),
    dict(
        type="table",
        box=[10, 80, 200, 130],
        n_rows=3,
        n_cols=2,
        head=1,
        cells=[
            dict(row=0, col=0, rows=1, cols=1, runs=[run(12, 82, W("ዕቃ", 0.99))], breaks=[]),
            dict(row=0, col=1, rows=1, cols=1, runs=[run(120, 82, W("ዋጋ", 0.99))], breaks=[]),
            dict(row=1, col=0, rows=1, cols=1, runs=[run(12, 100, W("=1+1", 0.99))], breaks=[]),
            dict(row=1, col=1, rows=1, cols=1, runs=[run(120, 100, W("1,250.50", 0.99))], breaks=[]),
            dict(row=2, col=0, rows=1, cols=1, runs=[run(12, 116)], breaks=[]),
            dict(row=2, col=1, rows=1, cols=1, runs=[run(120, 116, W("0911223344", 0.99))], breaks=[]),
        ],
    ),
]


class Engine(real.Engine):
    def load(self):
        if os.path.exists(self.dir + "/broken"):
            raise ValueError("no model here")
        self.ocr = True

    def now(self):
        self.name = dict(name=os.path.basename(self.dir), id="00000000", made="", note="")
        return self.name

    def one(self, n, im, amharic=True, turn=True):
        w = im.shape[1]
        time.sleep(0.05)
        if w == CRASH:
            os.kill(os.getpid(), 11)
        if w == HANG:
            time.sleep(60)
        if w == SLOW:
            time.sleep(1.2)
        if w == ODD:
            raise RuntimeError("ምስጢር secret words of a paper")
        b = BLOCKS()
        return dict(
            n=n,
            status="read",
            message="",
            width=w,
            height=im.shape[0],
            words=13,
            unsure=1,
            unread=1,
            sure=93,
            way="papers",
            own_text=False,
            turned=0,
            levelled=0.0,
            cut_out=False,
            cleaned=[],
            seconds=0.1,
            reader=self.name,
            blocks=b,
        ), im

    def pdf(self, path, amharic, only, limit):
        d = self.open(path)
        for i in range(len(d)):
            if only in (None, i + 1):
                import numpy as np

                p, im = self.one(i + 1, np.ascontiguousarray(d[i].render(scale=1).to_numpy()[..., :3]))
                p["own_text"] = bool(d[i].get_textpage().count_chars())
                yield p, im
        d.close()
