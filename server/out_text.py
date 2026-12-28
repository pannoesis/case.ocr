"""A paper as plain text, Markdown and JSON.

Plain text and Markdown: a doubtful word is written word[?]; what was found and not read, [unread]; a signature line with ink on it,
[signature]; a question seen to be unanswered, [blank]; one where that is not certain, [unclear].
"""

import json as J
import re
from datetime import date

from say import UNSURE, box, grid, lines, note, plain, question, ticked, tidy, written, wrong

BOX = {True: "[x] ", False: "[ ] ", None: "[?] "}
SIGN = {True: "☑ ", False: "☐ ", None: "☐? "}


def txt(j, P, marks):
    out = []
    for p in P:
        if len(P) > 1:
            out.append(("\n" if out else "") + f"--- page {p['n']} ---")
        if p["message"]:
            out.append(f"[{p['message']}]")
        for b in p["blocks"]:
            k = b["type"]
            if k == "table":
                out.append(
                    "\n".join(
                        "\t".join(" / ".join(plain(l, marks) for l in lines(c)) if c else "" for c in r)
                        for r in grid(b)
                    )
                )
            elif k == "field":
                s = tidy(plain(question(b), marks))
                a = note(b) or plain(b["answer"], marks)
                s = f"{s}: {a}" if s else a
                if b["options"]:
                    s = s.rstrip() + " " + "  ".join(BOX[o["on"]] + plain(o["runs"], marks) for o in b["options"])
                out.append(s)
            elif k == "picture":
                out.append("[picture]")
            else:
                out.append(plain(b["runs"], marks))
    return "\n".join(out) + "\n"


def escaped(s):
    s = re.sub(r"([\\`*_|<>#\[\]])", r"\\\1", s)
    return re.sub(r"^(\s*)([-+]|\d+[.)])(?=\s)", lambda m: m[1] + m[2][:-1] + "\\" + m[2][-1], s)


def md(j, P, marks):
    out = []
    t = lambda rs: escaped(plain(rs, marks)).replace("\\[?\\]", "[?]").replace("\\[unread\\]", "[unread]")
    for p in P:
        if len(P) > 1:
            out.append(f"---\n\n*Page {p['n']}*" if out else f"*Page {p['n']}*")
        if p["message"]:
            out.append(f"*{p['message']}*")
        for b in p["blocks"]:
            k = b["type"]
            if k == "table":
                rows = [["<br>".join(t(l) for l in lines(c)) if c else "" for c in r] for r in grid(b)]
                if rows:
                    out.append(
                        "\n".join(
                            ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * b["n_cols"]]
                            + ["| " + " | ".join(r) + " |" for r in rows[1:]]
                        )
                    )
            elif k == "field":
                a = note(b) or t(b["answer"])
                q = tidy(t(question(b)))
                s = f"**{q}:** {a}" if q else a
                if b["options"]:
                    s = s.rstrip() + " " + "  ".join(SIGN[o["on"]] + t(o["runs"]) for o in b["options"])
                out.append(s.strip() + "  ")
            elif k == "picture":
                out.append("*[picture]*")
            elif k == "heading":
                out.append("## " + t(b["runs"]))
            else:
                out.append(t(b["runs"]))
    return re.sub(r"  \n\n(?=\*\*)", "  \n", "\n\n".join(x for x in out if x)) + "\n"


ABOUT = {
    "pages": "One entry a page, in order. Places are in dots of that page's picture (width by height), as [left, top, right, bottom], after the page was turned and levelled.",
    "blocks": "What the page says, in reading order. type: heading, text, item (of a list), margin (page header or footer), field (a question and its answer), table, picture.",
    "text": "The text of a block or a cell, without marks.",
    "sure": "How sure the reader is, from 0 to 1.",
    "doubtful": f"True for a word under {UNSURE}. Check it against the paper.",
    "corrected": "True where a person typed the text; `read` keeps what the reader had read.",
    "wrong": "True where a person marked the reading as wrong and did not correct it. Do not use it.",
    "unread": "True where writing was found and could not be read.",
    "field": "label and answer as text; state: answered, blank (seen to be empty), unclear, signature (ink on a signature line), unread. options are tick boxes; ticked: yes, no, unknown.",
    "table": "rows holds the text cell by cell, a joined cell once at its top left; cells holds their row and col from 0, how many rows and cols they span, and their pieces.",
}


def json(j, P, marks):
    def piece(r):
        W = [
            dict(
                text=w[0],
                sure=round(w[1], 3),
                doubtful=w[1] < UNSURE and written(w[0]),
                left=a[0],
                right=a[1],
                **(dict(corrected=True, read=w[2]) if len(w) > 2 else {}),
                **(dict(wrong=True) if wrong(r, i) else {}),
            )
            for i, (w, a) in enumerate(zip(r["words"], r.get("at") or [[r["box"][0], r["box"][2]]] * len(r["words"])))
            if w[0]
        ]
        return dict(
            text=r["text"],
            box=r["box"],
            sure=round(r["conf"], 3),
            unread=bool(r["unread"]),
            **(dict(corrected=True, read=r["read"]) if r.get("fixed") else {}),
            **(dict(wrong=True) if wrong(r) else {}),
            words=W,
        )

    def block(b):
        k = b["type"]
        o = dict(type=k, box=[round(v, 1) for v in box(b)])
        if k == "field":
            n = note(b).strip("[]")
            st = n or (
                "answered"
                if plain(b["answer"], False).replace("[unread]", "").strip() or any(x["on"] for x in b["options"])
                else "unread"
                if b["answer"]
                else "unclear"
            )
            return dict(
                **o,
                number=plain(b["number"], False),
                label=tidy(plain(b["label"], False)),
                second_label=tidy(plain(b["second"], False)),
                answer=" ".join(r["text"] for r in b["answer"] if r["text"]),
                state=st,
                **(dict(wrong=True) if b.get("wrong") else {}),
                options=[
                    dict(text=plain(x["runs"], False), ticked=ticked(x), box=[round(v, 1) for v in x["box"]])
                    for x in b["options"]
                ],
                label_pieces=[piece(r) for r in b["number"] + b["label"] + b["second"]],
                answer_pieces=[piece(r) for r in b["answer"]],
                option_pieces=[piece(r) for x in b["options"] for r in x["runs"]],
            )
        said = lambda c: "\n".join(" ".join(r["text"] for r in l if r["text"]) for l in lines(c))
        if k == "table":
            return dict(
                **o,
                rows=[[said(c) if c else "" for c in r] for r in grid(b)],
                cells=[
                    dict(
                        row=c["row"],
                        col=c["col"],
                        rows=c["rows"],
                        cols=c["cols"],
                        text=said(c),
                        pieces=[piece(r) for r in c["runs"]],
                    )
                    for c in b["cells"]
                ],
            )
        return dict(**o, text=" ".join(r["text"] for r in b["runs"] if r["text"]), pieces=[piece(r) for r in b["runs"]])

    reader = next((p["reader"] for p in P if p.get("reader")), None)
    return (
        J.dumps(
            dict(
                about=ABOUT,
                name=j["name"],
                added=j["added"],
                made=date.today().isoformat(),
                reader=reader,
                pages=[
                    dict(
                        page=p["n"],
                        state=p["status"],
                        message=p["message"],
                        width=p["width"],
                        height=p["height"],
                        turned=p.get("turned", 0),
                        levelled=p.get("levelled", 0),
                        words=p["words"],
                        doubtful=p["unsure"],
                        unread=p["unread"],
                        corrected=p["fixed"],
                        marked_wrong=p.get("wrong", 0),
                        blocks=[block(b) for b in p["blocks"]],
                    )
                    for p in P
                ],
            ),
            ensure_ascii=False,
            indent=1,
        )
        + "\n"
    )
