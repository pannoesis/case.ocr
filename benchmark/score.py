#!/usr/bin/env python3
"""Scores lines read by any system against the official test part of the Fidel dataset. Needs Python 3.10 or later and nothing else.

    score.py test_labels.csv predictions/case-ocr.tsv [more.tsv ...] [--train train_labels.csv] [--json out.json]

test_labels.csv and train_labels.csv come from https://huggingface.co/datasets/upanzi/fidel-dataset (the transcriptions are CC BY-NC-SA
4.0, so they are not copied here). A prediction file has one line for each picture: its file name, a tab, the text.

CER  letters to insert, remove or replace, divided by the letters of the true text. WER: the same for words.
     macro: the mean over lines. micro: all errors over all letters. Both text and truth are first put in Unicode's NFC form, invisible
     marks are dropped and every run of spaces becomes one space. Nothing else is changed: a wrong space or mark counts as an error.
+-   half the width of the 95 % interval, from 1,000 draws of whole source pages (lines of one page are not independent).
new  with --train: only lines that share no run of 18 letters with the training text, as many test sentences were also written by a
     person whose page is in the training part.
held all writers of the test also wrote lines of the training part. These handwritten lines are by the 38 writers in held_back_writers.txt,
     of whom CaseOCR's reader was shown nothing. Other systems may have been trained on them.
"""

import argparse, csv, json, os, random, re, sys, unicodedata


def clean(s):
    return re.sub(r"\s+", " ", re.sub("[\ufeff\u200b-\u200f\u2060]", "", unicodedata.normalize("NFC", s))).strip()


def distance(a, b):
    """Edit distance of two sequences: Myers' bit vectors, with one long integer as the vector."""
    if not a or not b:
        return len(a) or len(b)
    at = {}
    for i, c in enumerate(a):
        at[c] = at.get(c, 0) | 1 << i
    full, top = (1 << len(a)) - 1, 1 << len(a) - 1
    up, down, d = full, 0, len(a)
    for c in b:
        same = at.get(c, 0)
        v = same | down
        h = (((same & up) + up) ^ up) | same
        plus, minus = down | ~(h | up) & full, up & h
        d += bool(plus & top) - bool(minus & top)
        plus, minus = plus << 1 | 1, minus << 1
        up, down = (minus | ~(v | plus)) & full, plus & v & full
    return d


def runs(s, n=18):
    s = s.replace(" ", "")
    return (s[i : i + n] for i in range(len(s) - n + 1))


def measure(rows, draws=1000):
    """rows: (page, letter errors, letters, word errors, words)"""
    if not rows:
        return None
    pages = {}
    for r in rows:
        q = pages.setdefault(r[0], [0] * 7)
        for k, v in enumerate((1, r[1], r[2], r[3], r[4], r[1] / r[2], r[3] / r[4])):
            q[k] += v
    P, rnd = list(pages.values()), random.Random(1)

    def figures(S):
        n, e, l, f, w, c, u = (sum(x) for x in zip(*S))
        return dict(cer=100 * c / n, cer_micro=100 * e / l, wer=100 * u / n, wer_micro=100 * f / w)

    F = figures(P) | dict(exact=100 * sum(r[1] == 0 for r in rows) / len(rows), lines=len(rows), pages=len(P))
    D = [figures(rnd.choices(P, k=len(P))) for _ in range(draws)]
    for k in ("cer", "cer_micro", "wer", "wer_micro"):
        v = sorted(d[k] for d in D)
        F[k + "_half"] = (v[int(0.975 * draws)] - v[int(0.025 * draws)]) / 2
    return F


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("labels")
    a.add_argument("read", nargs="+")
    a.add_argument("--train", help="train_labels.csv: also score the lines whose text is new")
    a.add_argument("--json", help="write every figure here")
    a.add_argument("--draws", type=int, default=1000)
    a = a.parse_args()
    held = set(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "held_back_writers.txt")).read().split())
    truth, theirs = {}, set()
    for r in csv.DictReader(open(a.labels, encoding="utf-8-sig", newline="")):
        if clean(r["line_text"]):
            truth[r["image_filename"]] = (r["type"], clean(r["line_text"]))
            if r["type"] == "handwritten" and r["writer"].strip() in held:
                theirs.add(r["image_filename"])
    old = set()
    if a.train:
        test = {}
        for f, (_, t) in truth.items():
            for g in runs(t):
                test.setdefault(g, []).append(f)
        for r in csv.DictReader(open(a.train, encoding="utf-8-sig", newline="")):
            for g in runs(clean(r["line_text"])):
                old.update(test.pop(g, ()))
    out = {}
    print(f"{'':34}{'lines':>7}{'CER':>8}{'+-':>6}{'micro':>8}{'WER':>8}{'+-':>6}{'micro':>8}{'exact':>8}")
    for f in a.read:
        name = re.sub(r".*/|\.tsv$", "", f)
        said = dict((l.rstrip("\n").split("\t") + [""])[:2] for l in open(f, encoding="utf-8"))
        missing = [k for k in truth if k not in said]
        if missing:
            print(f"{name}: {len(missing)} of {len(truth)} lines have no answer and are left out", file=sys.stderr)
        rows = {}
        for k, (kind, t) in truth.items():
            if k not in said:
                continue
            s = clean(said[k])
            r = (re.sub(r"_line.*", "", k), distance(t, s), len(t), distance(t.split(), s.split()), len(t.split()))
            for part in [kind, "all"] + ([kind + ", new text", "all, new text"] if a.train and k not in old else []):
                rows.setdefault(part, []).append(r)
            if k in theirs:
                rows.setdefault("handwritten, held back", []).append(r)
        out[name] = {}
        for part in sorted(rows):
            m = out[name][part] = measure(rows[part], a.draws)
            print(
                f"{name + '  ' + part:34}{m['lines']:7}{m['cer']:8.2f}{m['cer_half']:6.2f}{m['cer_micro']:8.2f}"
                f"{m['wer']:8.2f}{m['wer_half']:6.2f}{m['wer_micro']:8.2f}{m['exact']:8.2f}"
            )
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
