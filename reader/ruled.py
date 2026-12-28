"""What a form prints besides words: lines to write on, table cells, one-letter boxes, tick boxes. Pure picture work."""

import cv2
import numpy as np

INK = 185  # darker than this on a cleaned page is ink: pencil and a dry pen count
H0 = 28  # the page is looked at in a size where a text line is this high


class Rules:
    """s.write: lines to write on (x0, x1, y); s.tables: lists of cells (box, r0, r1, c0, c1); s.combs: rows of one-letter boxes
    (box, n); s.ticks: tick boxes (box, on). s.ink: writing without the rules, 1 = ink, in page pixels."""

    def __init__(self, w, h, fine=None):
        k = float(np.clip(H0 / max(h, 4), 0.25, 4))
        p = cv2.resize(w, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        self.k = k
        clean = (p < INK).astype(np.uint8)
        b = (
            clean
            if fine is None
            else (
                cv2.resize(fine, p.shape[::-1], interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC) < INK
            ).astype(np.uint8)
        )
        one = lambda x, y: np.ones((y, x), np.uint8)
        m = cv2.morphologyEx
        thick = cv2.dilate(b, one(1, 2))
        hor = m(thick, cv2.MORPH_OPEN, one(int(1.9 * H0), 1))
        ver = m(cv2.dilate(b, one(2, 1)), cv2.MORPH_OPEN, one(1, int(1.35 * H0)))
        hor = m(hor, cv2.MORPH_CLOSE, one(25, 1))
        ver = m(ver, cv2.MORPH_CLOSE, one(1, 25))
        hor[m(hor, cv2.MORPH_OPEN, one(1, 9)) > 0] = 0
        ver[m(ver, cv2.MORPH_OPEN, one(9, 1)) > 0] = 0  # a black area is not a rule
        self.tables, self.combs = self.cells(hor, ver, p.shape)
        self.ticks = self.boxes(b, clean)
        thin = b & (1 - m(b, cv2.MORPH_OPEN, one(1, 6)))
        dots = m(m(thin, cv2.MORPH_CLOSE, one(17, 1)), cv2.MORPH_OPEN, one(int(2.3 * H0), 1))
        grid = np.zeros_like(b)
        for t in self.tables:
            x0, y0, x1, y1 = self.around(t)
            grid[int(y0 * k) : int(y1 * k) + 1, int(x0 * k) : int(x1 * k) + 1] = 1
        self.write = []
        line = cv2.dilate((dots | hor) & (1 - grid), one(3, 3))
        n, lab, st, _ = cv2.connectedComponentsWithStats(line, connectivity=8)
        for i, (x, y, ww, hh, _) in enumerate(st[1:n], 1):
            if ww < 2.3 * H0 or hh > 0.5 * H0 + 0.03 * ww:
                continue
            if even(lab[y : y + hh, x : x + ww] == i, b[y : y + hh, x : x + ww]) and clear(b, x, y, ww, hh):
                self.write.append(((x + 1) / k, (x + ww - 1) / k, (y + hh / 2) / k))
            else:
                line[y : y + hh, x : x + ww][lab[y : y + hh, x : x + ww] == i] = 0
        rules = cv2.dilate(hor, one(3, 3)) | cv2.dilate(ver, one(3, 3)) | line
        self.ink = cv2.resize(
            clean & (1 - rules), w.shape[::-1], interpolation=cv2.INTER_AREA if k > 1 else cv2.INTER_NEAREST
        )

    @staticmethod
    def around(t):
        b = np.float64([c[0] for c in t])
        return (*b[:, :2].min(0), *b[:, 2:].max(0))

    def cells(self, hor, ver, shape):
        """Cells are the white between the rules, so merged cells and slightly bent tables need no special case."""
        grid = cv2.dilate(hor | ver, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(grid, connectivity=8)
        tables, combs = [], []
        for i in range(1, n):
            x, y, w, h, _ = st[i]
            if w < 2.5 * H0 or h < 0.9 * H0:
                continue
            m = np.pad((lab[y : y + h, x : x + w] != i).astype(np.uint8), 1, constant_values=1)
            nn, l2, s2, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
            out = l2[0, 0]
            c = []
            for j in range(1, nn):
                a, b, cw, ch, ar = s2[j]
                if j != out and cw > 0.45 * H0 and ch > 0.45 * H0 and ar > 0.7 * cw * ch:
                    c.append([a + x - 1, b + y - 1, a + x - 1 + cw, b + y - 1 + ch])
            if len(c) < 3:
                continue
            c = np.float64(c)
            cw, ch = c[:, 2] - c[:, 0], c[:, 3] - c[:, 1]
            one_row = np.ptp((c[:, 1] + c[:, 3]) / 2) < 0.5 * np.median(ch)
            if (
                one_row
                and len(c) >= 4
                and np.median(cw) < 1.9 * np.median(ch)
                and np.percentile(cw, 90) < 1.6 * np.median(cw)
                and np.median(ch) < 3 * H0
            ):
                combs.append(((*(c[:, :2].min(0) / self.k), *(c[:, 2:].max(0) / self.k)), len(c)))
                continue
            R, C = steps(c[:, 1], c[:, 3], 0.45 * H0), steps(c[:, 0], c[:, 2], 0.45 * H0)
            if len(R) < 3 or len(C) < 3:
                continue  # one row or one column of boxes is a frame, not a table
            near = lambda e, v: int(np.argmin(np.abs(np.float64(e) - v)))
            tables.append(
                [
                    (
                        tuple(q / self.k),
                        near(R, q[1]),
                        max(near(R, q[3]), near(R, q[1]) + 1),
                        near(C, q[0]),
                        max(near(C, q[2]), near(C, q[0]) + 1),
                    )
                    for q in c
                ]
            )
        return tables, combs

    def boxes(self, b, clean):
        """Small hollow squares, ticked or not: four short strokes that meet."""
        one = lambda x, y: np.ones((y, x), np.uint8)
        L = int(0.6 * H0)
        hs, vs = (
            cv2.morphologyEx(cv2.dilate(b, d), cv2.MORPH_OPEN, k)
            for d, k in ((one(1, 2), one(L, 1)), (one(2, 1), one(1, L)))
        )
        out = []
        n, _, st, _ = cv2.connectedComponentsWithStats(hs, connectivity=8)
        S = [s for s in st[1:n] if 0.8 * H0 <= s[2] <= 2.0 * H0 and s[3] <= 0.35 * H0]
        for i, a in enumerate(S):
            for c in S:
                d = c[1] - a[1]
                if not (
                    0.55 * a[2] < d < 1.5 * a[2]
                    and abs(a[0] - c[0]) < 0.2 * H0
                    and abs(a[0] + a[2] - c[0] - c[2]) < 0.25 * H0
                ):
                    continue
                x0, x1, y0, y1 = min(a[0], c[0]), max(a[0] + a[2], c[0] + c[2]), a[1], c[1] + c[3]
                r = max(2, int(0.12 * H0))
                side = [vs[y0:y1, max(0, x - r) : x + r + 1].any(1).mean() if x >= 0 else 0 for x in (x0, x1)]
                if min(side) < 0.75:
                    continue
                e = max(3, int(0.2 * H0))
                q = clean[y0 + e : y1 - e, x0 + e : x1 - e]
                if q.size == 0 or any(
                    abs(x0 / self.k - o[0][0]) < 0.5 * H0 / self.k and abs(y0 / self.k - o[0][1]) < 0.5 * H0 / self.k
                    for o in out
                ):
                    continue
                f = float(q.mean())
                if f > 0.6:
                    continue
                out.append(((x0 / self.k, y0 / self.k, x1 / self.k, y1 / self.k), f > 0.07))
        if all(on for _, on in out):
            return []  # tick boxes on a form are never all ticked; round letters look so
        size = lambda o: np.float64((o[0][2] - o[0][0], o[0][3] - o[0][1]))
        lone = lambda o: (
            b[
                max(0, int(o[0][1] * self.k) - 6) : max(1, int(o[0][1] * self.k) - 2),
                int(o[0][0] * self.k) : int((o[0][0] * 0.5 + o[0][2] * 0.5) * self.k),
            ].mean()
            < 0.3
        )  # a letter has neighbours, a box stands free
        out = [
            o
            for o in out
            if lone(o)
            and any(
                q is not o
                and np.all(np.abs(size(o) - size(q)) < 0.12 * size(q))
                and (abs(o[0][1] - q[0][1]) < 2 * size(o)[1] or abs(o[0][0] - q[0][0]) < 0.5 * size(o)[0])
                for q in out
            )
        ]  # and is never the only one
        fat = cv2.dilate(b, one(3, 3))
        for q, _ in list(out):  # a tick over the edge hides its box: look for the same square again along the row
            w, h, y0 = int((q[2] - q[0]) * self.k), int((q[3] - q[1]) * self.k), int(q[1] * self.k)
            for y in range(max(0, y0 - 5), min(b.shape[0] - h - 1, y0 + 6), 2):
                a = (
                    np.cumsum(np.pad((fat[y] & fat[min(y + 1, b.shape[0] - 1)]).astype(int) + 0, (1, 0))),
                    np.cumsum(np.pad(fat[y + h - 2].astype(int), (1, 0))),
                )
                v = fat[y + 1 : y + h - 1].mean(0)
                n = b.shape[1] - w
                ok = np.flatnonzero(
                    ((a[0][w : w + n] - a[0][:n]) > 0.9 * w)
                    & ((a[1][w : w + n] - a[1][:n]) > 0.9 * w)
                    & (v[1 : n + 1] > 0.85)
                    & (v[w - 2 : w - 2 + n] > 0.85)
                )
                for x in ok:
                    if all(
                        abs(x / self.k - o[0][0]) > 0.5 * w / self.k or abs(y / self.k - o[0][1]) > h / self.k
                        for o in out
                    ):
                        e = max(3, int(0.2 * H0))
                        f = float(clean[y + e : y + h - e, x + e : x + w - e].mean())
                        if f < 0.7:
                            out.append(((x / self.k, y / self.k, (x + w) / self.k, (y + h) / self.k), f > 0.07))

        def inword(
            o,
        ):  # letters close by on both sides: the O of a big heading. The two dots that end a question are no letter
            x0, y0, x1, y1 = (int(v * self.k) for v in o[0])
            w = max(4, int(0.3 * (x1 - x0)))
            m = (y1 - y0) // 5
            tall = lambda q: q.size > 0 and q.any(1).mean() > 0.55
            return tall(b[y0 + m : y1 - m, max(0, x0 - 4 - w) : max(1, x0 - 4)]) and tall(
                b[y0 + m : y1 - m, x1 + 5 : x1 + 5 + w]
            )

        def square(o):  # an O has no corners
            x0, y0, x1, y1 = (int(v * self.k) for v in o[0])
            w = max(3, int(0.16 * (x1 - x0)))
            c = [b[max(0, y - 2) : y + w, max(0, x - 2) : x + w] for x in (x0, x1 - w) for y in (y0, y1 - w)]
            return sum(q.size > 0 and q.mean() > 0.12 for q in c) >= 3

        out = [o for o in out if square(o) and not inword(o)]
        for t in [self.around(t) for t in self.tables] + [c[0] for c in self.combs]:
            out = [
                o
                for o in out
                if not (t[0] - 3 < (o[0][0] + o[0][2]) / 2 < t[2] + 3 and t[1] - 3 < (o[0][1] + o[0][3]) / 2 < t[3] + 3)
            ]

        def ticked(q):  # only the middle counts: a thick or crooked wall is no tick
            x0, y0, x1, y1 = (v * self.k for v in q)
            w, h = 0.27 * (x1 - x0), 0.27 * (y1 - y0)
            m = clean[int(y0 + h) : int(y1 - h) + 1, int(x0 + w) : int(x1 - w) + 1]
            return m.size > 0 and float(m.mean()) > 0.08

        out = [(q, ticked(q)) for q, _ in out]
        return [] if len(out) < 2 or all(on for _, on in out) else out


def clear(b, x, y, w, h):
    """Writing stands on a rule. Under it is paper, but for a tail here and there; a line through letters has ink on both sides."""
    q = b[y + h + 2 : y + h + 3 + int(0.25 * H0), x : x + w]
    if q.size and q.any(0).mean() > 0.25:
        return False
    free = ~q.any(0) if q.size else np.ones(w, bool)
    free &= ~b[max(0, y - int(0.4 * H0)) : max(1, y - 1), x : x + w].any(
        0
    )  # and somewhere it lies bare, which no row of letters does
    e = np.flatnonzero(np.diff(np.concatenate(([0], free.astype(np.int8), [0]))))
    return len(e) > 0 and int((e[1::2] - e[::2]).max()) > 0.6 * H0


def even(m, b):
    """A rule is ink all along, or dots at one step. The feet of letters in a row are neither."""
    c = (b & cv2.dilate(m.astype(np.uint8), np.ones((3, 1), np.uint8))).any(0)
    if c.mean() > 0.85:
        return True
    s = np.flatnonzero(np.diff(np.concatenate(([0], c.astype(np.int8)))) == 1)
    if len(s) < 5:
        return False
    d = np.diff(s)
    q = float(np.median(d))
    return (
        q < 0.7 * H0 and float((np.abs(d - q) <= max(1.5, 0.25 * q)).mean()) > 0.6 and (c.mean() > 0.55 or q < 0.5 * H0)
    )


def steps(a, b, tol):
    """The edges of rows (or columns): starts and ends that lie together count once."""
    v = np.sort(np.concatenate([a, b]))
    out = [[v[0]]]
    for x in v[1:]:
        if x - out[-1][-1] <= tol:
            out[-1].append(x)
        else:
            out.append([x])
    return [float(np.mean(g)) for g in out]
