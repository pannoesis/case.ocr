"""Lines for the model to read -> TEXT/corpus_*.txt, digits shuffled so that no amount, date or code is likelier than another."""

import bz2, html, random, re, sys
from training.language.texts import L, bare, fidel, runs, split_names
from training.recogniser.gen import META
from training.recogniser.model import vocab
from training.recogniser.text import Text
from training.recogniser import forms

r = random.Random(11)
stop = lambda s: re.sub(
    r" ?(::|፡፡|: :|፡ ፡)", "።", s
)  # one sign for the end of a sentence; half of Fidel types it as two colons
mix = lambda s: "".join(r.choice("0123456789") if c in "0123456789" else c for c in stop(s))


def tight(s):  # Fidel puts a space before every sign; most papers do not
    s = re.sub(r" ([፣፤።፥፦፧:,.!?)\]%])", r"\1", s)
    s = re.sub(r"([(\[]) ", r"\1", s)
    return re.sub(r" ?([/-]) ?", r"\1", s)


def save(n, a):
    a = [x for x in a if len(x) > 1]
    open(f"{L}/corpus_{n}.txt", "w").write("\n".join(a) + "\n")
    print(n, len(a), "lines", sum(map(len, a)), "letters", flush=True)


def cut(T, a, no):
    """Mostly Ethiopic paragraphs, in pieces as long as a written line, less the ones kept for scoring."""
    out = []
    for q in a:
        q = T.clean(q.lstrip("*#:;| "))
        e = sum(0x1200 <= ord(c) <= 0x137F for c in q)
        if e < 12 or e < 0.6 * len(q.replace(" ", "")):
            continue
        w = q.split()
        while w:
            n = r.randint(5, 13)
            s = " ".join(w[:n])
            w = w[n:]
            if not runs(s) & no:
                out.append(s)
    return out


def web(T, no):
    """FineWeb-2, Amharic, test part; web_text.txt holds the parquet's text column, one paragraph a line."""
    return list(dict.fromkeys(cut(T, open(f"{L}/web_text.txt", encoding="utf-8"), no)))


def wiki(T, no):
    """Plain sentences from the Amharic Wikipedia dump, markup dropped, cut to line length."""
    out = []
    for p in re.findall(
        r"<ns>0</ns>.*?<text[^>]*>(.*?)</text>",
        bz2.open(f"{L}/amwiki.xml.bz2", "rt", encoding="utf-8").read(),
        re.S,
    ):
        p = html.unescape(html.unescape(p))
        p = re.sub(r"<!--.*?-->|<ref[^>/]*/>|<ref.*?</ref>|<(math|gallery|table)\b.*?</\1>", " ", p, flags=re.S)
        for _ in range(4):
            p = re.sub(r"\{\{[^{}]*\}\}|\{\|[^{}]*\|\}", " ", p)
        p = re.sub(r"\[\[(?:[^\[\]|]*\|)?([^\[\]|]*)\]\]", r"\1", p)
        p = re.sub(r"\[https?:\S+ ?([^\]]*)\]", r"\1", p)
        p = re.sub(r"https?:\S+|<[^>]+>|'{2,}|={2,}|\[\[[^\]]*\]\]", " ", p)
        out += cut(T, p.split("\n"), no)
    return list(dict.fromkeys(out))


if __name__ == "__main__":
    b, no = fidel()
    T = split_names(Text(vocab(META), 4242, [t for t, _ in b]), False)
    T.sent = [t for t in (T.clean(t) for t, _ in b) if t]
    T.words = [w for s in T.sent for w in s.split() if 1 < len(w) < 18]
    seen, f = set(), []
    for t, k in b:
        t = T.clean(t)
        if bare(t) in seen:
            continue
        seen.add(bare(t))
        f.append(mix(tight(t) if r.random() < 0.5 else t))
    save("fidel", f)
    out = []
    while len(out) < 30000:
        s = T.clean(" ".join(t for k, t in forms.line(T) if t))
        if s:
            out.append(mix(s))
    save("forms", out)
    save("values", [mix(T.clean(T.value())) for _ in range(30000)])
    for n, f in (("wiki", wiki), ("web", web)):
        if n in sys.argv:
            save(n, [mix(s) for s in f(T, no)])
