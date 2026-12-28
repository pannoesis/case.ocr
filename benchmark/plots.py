#!/usr/bin/env python3
"""Draws every figure of docs/research from the files in results/. Needs matplotlib.    plots.py [FIGURE ...]"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "docs" / "research" / "figures"
OURS, PALE, REST, INK, SOFT, LINE = "#3a4fc4", "#aab4ea", "#a3abb2", "#18202e", "#5a6573", "#dfe3e6"
plt.rcParams.update(
    {
        "font.family": ["Lato", "DejaVu Sans", "Noto Sans Ethiopic"],
        "font.size": 10.5,
        "text.color": INK,
        "axes.labelcolor": SOFT,
        "xtick.color": SOFT,
        "ytick.color": INK,
        "axes.edgecolor": LINE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "svg.fonttype": "path",
        "svg.hashsalt": "case-ocr",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)
load = lambda n: json.loads((HERE / "results" / f"{n}.json").read_text())


def save(f, name):
    OUT.mkdir(parents=True, exist_ok=True)
    f.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=0.18, metadata={"Date": None})
    plt.close(f)


def bars(ax, names, values, colours, form="{:.1f}", room=1.22):
    y = range(len(names))[::-1]
    ax.barh(y, values, color=colours, height=0.62)
    ax.set_yticks(list(y), names)
    ax.set_xlim(0, max(values) * room)
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    for i, v in zip(y, values):
        ax.text(v + max(values) * 0.015, i, form.format(v), va="center", color=INK)


def systems():
    """CER on the official test for each kind of text: every system, best on handwriting first."""
    S = [s for s in load("systems") if "without" not in s["name"]]
    S.sort(key=lambda s: ("other" in s["by"], s["handwritten"]["cer_micro"]))
    f, A = plt.subplots(
        1, 3, figsize=(12, 0.46 * len(S) + 1.1), sharey=True, gridspec_kw=dict(width_ratios=(1.5, 1, 1))
    )
    for ax, k, t in zip(A, ("handwritten", "typed", "synthetic"), ("Handwritten", "Typed", "Synthetic")):
        v = [s[k].get("cer_micro") for s in S]
        names = [s["name"] + ("" if s["by"] == "us" else " †" if "other" in s["by"] else " *") for s in S]
        bars(
            ax,
            names,
            [x or 0 for x in v],
            [OURS if s["ours"] else "#dde2e6" if "other" in s["by"] else REST for s in S],
        )
        for note, x in zip(ax.texts, v):
            if x is None:
                note.set_text("not reported")
        ax.set_title(t)
    f.supxlabel(
        "Letters read wrong (CER, %), official Fidel test. Shorter is better. The three scales differ.   * reported by others   † reported by others, on other test lines",
        color=SOFT,
        fontsize=10,
    )
    f.tight_layout(w_pad=2)
    save(f, "systems")


def ladder():
    """What each step brought, on the same 6,035 handwritten and 5,924 typed test lines."""
    L = load("ladder")
    f, A = plt.subplots(1, 2, figsize=(10.5, 0.5 * len(L) + 0.8), sharey=True)
    for ax, k, t in zip(A, ("handwritten", "typed"), ("Handwritten", "Typed")):
        bars(ax, [s["name"] for s in L], [s[k] for s in L], [REST] + [PALE] * (len(L) - 2) + [OURS])
        ax.set_title(t)
    f.supxlabel("Letters read wrong (macro CER, %) after each step", color=SOFT, fontsize=10)
    f.tight_layout(w_pad=2)
    save(f, "ladder")


def line(ax, x, y, colour=OURS, label=None, form="{:.1f}", up=True, marks=True):
    ax.plot(
        x, y, color=colour, lw=2, marker="o" if marks else None, ms=7, mec="white", mew=1.4, label=label, clip_on=False
    )
    if form:
        for a, b in zip(x, y):
            ax.annotate(
                form.format(b), (a, b), (0, 9 if up else -16), textcoords="offset points", ha="center", color=INK
            )
    ax.grid(axis="y", color=LINE, lw=0.8)
    ax.set_axisbelow(True)


def few():
    """How many real lines are needed."""
    F = load("few")
    f, A = plt.subplots(1, 2, figsize=(10.5, 3.5))
    x = range(len(F))
    for ax, k, t in zip(A, ("handwritten", "typed"), ("Handwritten", "Typed")):
        line(ax, list(x), [r[k] for r in F])
        ax.set_xticks(list(x), [f"{r['lines']:,}" for r in F])
        ax.set_ylim(0, max(r[k] for r in F) * 1.18)
        ax.set_title(t)
        ax.set_xlabel("Real lines in training")
    A[0].set_ylabel("Letters read wrong (CER, %)")
    f.tight_layout(w_pad=2.5)
    save(f, "data-efficiency")


def orders():
    """How much context the letter model needs."""
    O = load("orders")
    k = ["0", "1", "2", "3", "4", "5"]
    f, A = plt.subplots(1, 3, figsize=(11, 3.2))
    names = ["none"] + k[1:]
    line(A[0], range(1, 6), [O[i]["bits"] for i in k[1:]])
    line(A[1], range(6), [O[i]["cer"] for i in k])
    line(A[2], range(6), [O[i]["wer"] for i in k])
    A[0].set_title("Bits to predict the next letter")
    A[1].set_title("Letters read wrong (CER, %)")
    A[2].set_title("Words read wrong (WER, %)")
    A[0].set_xticks(range(1, 6), names[1:])
    for a in A[1:]:
        a.set_xticks(range(6), names)
    for a, key in zip(A, ("bits", "cer", "wer")):
        a.set_ylim(0, max(O[i][key] or 0 for i in k) * 1.2)
        a.set_xlabel("Length of the runs of letters")
    f.tight_layout(w_pad=2.5)
    save(f, "context")


def words():
    """Are rare words lost to common ones? Handwritten lines."""
    W, N = load("errors")["handwritten"]["words"], load("errors-no-letter-model")["handwritten"]["words"]
    f, ax = plt.subplots(figsize=(7.6, 2.9))
    rows = list(W)
    for i, b in zip(range(len(rows))[::-1], rows):
        p, q = (100 * v[b]["right"] / v[b]["words"] for v in (N, W))
        ax.plot([p, q], [i, i], color=LINE, lw=5, zorder=1, solid_capstyle="round")
        ax.scatter([p], [i], s=80, color=REST, zorder=2, label="Reader alone" if not i else None)
        ax.scatter([q], [i], s=80, color=OURS, zorder=2, label="With the letter model" if not i else None)
        ax.text(p - 1.6, i, f"{p:.0f}", ha="right", va="center", color=SOFT)
        ax.text(q + 1.6, i, f"{q:.0f}", ha="left", va="center")
    ax.set_yticks(range(len(rows))[::-1], [r[0].upper() + r[1:] for r in rows])
    ax.set_ylabel("Word seen in training text")
    ax.set_xlabel("Handwritten words read exactly right (%)")
    ax.set_xlim(25, 95)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1), ncol=2)
    save(f, "rare-words")


def errors():
    """The kinds of mistake."""
    E = load("errors")
    order = [k for k in E["handwritten"]["kinds"] if k != "other"] + ["other"]
    f, A = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True)
    for ax, k in zip(A, ("handwritten", "typed")):
        n = E[k]["errors"]
        bars(
            ax,
            [o[0].upper() + o[1:] for o in order],
            [100 * E[k]["kinds"].get(o, 0) / n for o in order],
            OURS,
            "{:.1f} %",
        )
        ax.set_title(f"{k.capitalize()}, {n:,} mistakes")
    f.tight_layout(w_pad=2)
    save(f, "mistakes")


def vowels():
    """Right consonant, wrong vowel: which order is taken for which. Handwritten lines."""
    V = {(p, q): n for p, q, n in load("errors")["handwritten"]["vowels"] if p < 7 and q < 7}
    M = [[V.get((p, q), 0) for q in range(7)] for p in range(7)]
    f, ax = plt.subplots(figsize=(5.4, 4.7))
    top = max(map(max, M))
    ax.imshow(M, cmap=LinearSegmentedColormap.from_list("one", ["#f4f5fc", OURS, "#1b2874"]), vmin=0, vmax=top)
    names = [f"{chr(0x1208 + i)}  {v}" for i, v in enumerate(("ä", "u", "i", "a", "e", "ə", "o"))]
    ax.set_xticks(range(7), names, rotation=0, fontsize=9.5)
    ax.set_yticks(range(7), names, fontsize=9.5)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    for p in range(7):
        for q in range(7):
            ax.text(
                q,
                p,
                "" if p == q else M[p][q],
                ha="center",
                va="center",
                color="white" if M[p][q] > top * 0.45 else INK,
            )
    ax.set_xlabel("Vowel that was read")
    ax.set_ylabel("Vowel that was written")
    save(f, "vowels")


def learning():
    """The long training, from the record kept while it ran."""
    H = load("learning")
    f, A = plt.subplots(1, 2, figsize=(10.5, 3.4))
    for ax, k, t in zip(A, ("handwritten", "typed"), ("Handwritten", "Typed")):
        x, y = zip(*H[k])
        line(ax, [v / 1e6 for v in x], y, form=None, marks=False)
        for i in (0, -1):
            ax.annotate(f"{y[i]:.1f}", (x[i] / 1e6, y[i]), (0, 8), textcoords="offset points", ha="center")
        ax.set_ylim(0, max(y) * 1.2)
        ax.set_title(t)
        ax.set_xlabel("Lines read in training (millions)")
    A[0].set_ylabel("Letters read wrong (CER, %)")
    f.tight_layout(w_pad=2.5)
    save(f, "learning")


def forgetting():
    """Why the Amharic reader is a file of its own."""
    G = load("forgetting")
    f, ax = plt.subplots(figsize=(7.4, 1.5))
    bars(ax, [g["name"] for g in G], [g["other_scripts"] for g in G], [REST, REST, OURS])
    f.supxlabel("Letters of other scripts read wrong (CER, %)", color=SOFT, fontsize=10, y=-0.12)
    save(f, "forgetting")


ALL = dict(
    systems=systems,
    ladder=ladder,
    few=few,
    orders=orders,
    words=words,
    errors=errors,
    vowels=vowels,
    learning=learning,
    forgetting=forgetting,
)
if __name__ == "__main__":
    for n in sys.argv[1:] or ALL:
        try:
            ALL[n]()
            print(n)
        except FileNotFoundError as e:
            print(n, "waits for", Path(e.filename).name)
