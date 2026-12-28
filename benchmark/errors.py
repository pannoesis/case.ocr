#!/usr/bin/env python3
"""What kind of mistakes a system makes, seen through the Ethiopic script. Needs rapidfuzz.

    errors.py test_labels.csv predictions/case-ocr.tsv [--train train_labels.csv] [--json out.json]

In Unicode an Ethiopic letter is 0x1200 + 8 x consonant + vowel order, so a wrong letter can be split into two questions: was the
consonant read, and was the vowel. Four groups of consonants sound alike in Amharic and are swapped by writers themselves.
"""

import argparse, collections, csv, json

from rapidfuzz.distance import Levenshtein
from score import clean

ALIKE = {c: g for g in ("ሀሐኀኸ", "ሰሠ", "አዐ", "ጸፀ") for c in g}


def eth(c):
    return "\u1200" <= c <= "\u135a"


def first(c):  # the letter's first order: its consonant
    return chr(ord(c) & ~7)


def kind(a, b):
    if " " in (a, b):
        return "space"
    if a and b and eth(a) and eth(b):
        p, q = first(a), first(b)
        if p == q:
            return "right consonant, wrong vowel"
        if ALIKE.get(p, p) == ALIKE.get(q, q):
            return "consonant that sounds the same"
        return "wrong consonant, right vowel" if ord(a) & 7 == ord(b) & 7 else "consonant and vowel both wrong"
    if any(c.isdigit() or "\u1369" <= c <= "\u137c" for c in (a, b) if c):
        return "digit or numeral"
    if all(not c or not (c.isalnum() or eth(c)) for c in (a, b)):
        return "punctuation"
    if not a or not b:
        return "letter left out" if a else "letter added"
    return "other"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("labels"), a.add_argument("read"), a.add_argument("--train"), a.add_argument("--json")
    a = a.parse_args()
    truth = {
        r["image_filename"]: (r["type"], clean(r["line_text"]))
        for r in csv.DictReader(open(a.labels, encoding="utf-8-sig", newline=""))
    }
    words = collections.Counter()
    if a.train:
        for r in csv.DictReader(open(a.train, encoding="utf-8-sig", newline="")):
            words.update(clean(r["line_text"]).split())
    out = {}
    for part in ("handwritten", "typed"):
        K, pairs, vowel, op, seen = (collections.Counter() for _ in range(5))
        letters = 0
        for l in open(a.read, encoding="utf-8"):
            f, s = (l.rstrip("\n").split("\t") + [""])[:2]
            if truth.get(f, ("",))[0] != part or not truth[f][1]:
                continue
            t, s = truth[f][1], clean(s)
            letters += len(t)
            for o, i, j in Levenshtein.editops(t, s):
                p, q = "" if o == "insert" else t[i], "" if o == "delete" else s[j]
                op[o] += 1
                K[kind(p, q)] += 1
                if o == "replace":
                    pairs[p + q] += 1
                    if eth(p) and eth(q) and first(p) == first(q):
                        vowel[(ord(p) & 7, ord(q) & 7)] += 1
            if a.train:  # is a word read right when the training text never had it?
                T, S = t.split(), s.split()
                lost = {i for o, i, _ in Levenshtein.editops(T, S) if o != "insert"}
                for i, w in enumerate(T):
                    n = words[w]
                    b = (
                        "never"
                        if n == 0
                        else "1 to 9 times"
                        if n < 10
                        else "10 to 99 times"
                        if n < 100
                        else "100 times or more"
                    )
                    seen[b, i not in lost] += 1
        e = sum(op.values())
        out[part] = dict(
            letters=letters,
            errors=e,
            operations=dict(op),
            kinds=dict(K.most_common()),
            pairs=pairs.most_common(30),
            vowels=[[p, q, n] for (p, q), n in vowel.most_common()],
            words={
                b: dict(words=seen[b, True] + seen[b, False], right=seen[b, True])
                for b in ("never", "1 to 9 times", "10 to 99 times", "100 times or more")
            }
            if a.train
            else {},
        )
        print(
            f"\n{part}: {e} errors in {letters} letters;", ", ".join(f"{k} {100 * v / e:.1f} %" for k, v in op.items())
        )
        for k, v in K.most_common():
            print(f"  {k:34}{100 * v / e:6.1f} %")
        print("  most often:", "  ".join(f"{p[0]} as {p[1]} {n}" for p, n in pairs.most_common(12)))
        for b, v in out[part]["words"].items():
            print(f"  words seen {b:20}{v['words']:7}{100 * v['right'] / max(1, v['words']):7.1f} % right")
    if a.json:
        json.dump(out, open(a.json, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
