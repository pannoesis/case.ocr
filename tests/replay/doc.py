"""A second stand-in for the reader: it opens files with the real reader's own code and then, instead of reading, gives back what the
real reader said of the same invented page (tests/real), so that the web page can be tried with true readings while the laptop is loaded.
A page it does not know is empty. OCR_REPLAY_DELAY: seconds for one page."""

import copy, glob, importlib.util, json, os, sys, time
import cv2, numpy as np

REAL = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reader"))
KNOWN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "real")
s = importlib.util.spec_from_file_location("real_doc", REAL + "/doc.py")
real = importlib.util.module_from_spec(s)
s.loader.exec_module(real)
sys.path.remove(REAL)
Refused, pictures = real.Refused, real.pictures


def small(im):
    g = cv2.resize(
        im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (48, 64), interpolation=cv2.INTER_AREA
    ).astype(np.float32)
    return (g - g.mean()) / (g.std() + 1)


class Engine(real.Engine):
    def load(self):
        self.ocr = True
        self.all = []
        for f in sorted(glob.glob(KNOWN + "/*.json")):
            for p in json.load(open(f)):
                i = f"{f[:-5]}-{p['n']}.jpg"
                g = cv2.imread(f"{f[:-5]}-{p['n']}.given.png")
                im = cv2.imread(i)
                self.all.append((small(im), p, i, im.shape[1] / im.shape[0]))
                if g is not None:
                    self.all.append(
                        (small(g), {**p, "turned": 0}, i, g.shape[1] / g.shape[0])
                    )  # a photograph is cut out and made flat: this is how it was handed in

    def now(self):
        self.name = dict(name="replay", id="00000000", made="", note="")
        return self.name

    def one(self, n, im, amharic=True, turn=True):
        time.sleep(float(os.environ.get("OCR_REPLAY_DELAY", ".1")))
        best = None
        for turned in range(4 if turn else 1):
            q = np.ascontiguousarray(np.rot90(im, turned))
            t = small(q)
            for k, p, i, shape in self.all:
                d = float(np.abs(k - t).mean())
                if (best is None or d < best[0]) and abs(q.shape[1] / q.shape[0] - shape) < 0.06:
                    best = (d, p, i, turned)
        if best is None or best[0] > 0.22:
            h, w = im.shape[:2]
            return dict(
                n=n,
                status="empty",
                message="Nothing written was found on this page.",
                width=w,
                height=h,
                words=0,
                unsure=0,
                unread=0,
                sure=0,
                way="papers",
                own_text=False,
                turned=0,
                levelled=0.0,
                cut_out=False,
                cleaned=[],
                seconds=0.1,
                reader=self.name,
                blocks=[],
            ), im
        d, p, i, turned = best
        p = copy.deepcopy(p)
        p.update(n=n, reader=self.name, turned=turned * 90)
        return p, cv2.imread(i)

    def pdf(self, path, amharic, only, limit):
        d = self.open(path)
        for i in range(len(d)):
            if only in (None, i + 1):
                yield self.one(
                    i + 1,
                    np.ascontiguousarray(
                        d[i].render(scale=min(200 / 72, 3000 / max(d[i].get_size()))).to_numpy()[..., :3]
                    ),
                )
        d.close()
