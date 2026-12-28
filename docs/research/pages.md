# How a paper is read

1. **Open** (`server/look.py`). The file is opened in a short-lived helper with a memory limit. Photos and PDFs are accepted.
2. **Turn and cut out** (`reader/picture.py`, `reader/paper.py`). Pages lying sideways are turned, the sheet is cut from its background.
3. **Straighten** (`reader/level.py`). On a bent or folded sheet the lines of text are followed and made level before anything is cut.
4. **Find lines** (`reader/reading.py`, `reader/merge.py`). Indra's line finder and our own look at the page; their boxes are joined.
5. **Whose line is it?** (`reader/ethiopic.py`). A small gate decides. Lines without Ethiopic letters go to Indra exactly as before, so
   the languages it already knew are not affected.
6. **Read** (`reader/reading.py`, `reader/decode.py`). The Amharic reader gives several candidates for each letter, and a letter model helps
   to choose. That model has no opinion on figures or English: it cannot "correct" an amount or a code.
7. **Look twice at dates** (`reader/second.py`). Unclear dates and figures are read again at other widths.
8. **Understand the page** (`reader/ruled.py`, `reader/layout.py`, `reader/twins.py`). Rules, boxes and ticks are found; questions are joined to
   their answers, tables to rows and columns, and the two halves of a two-language paper are kept apart.
9. **Say what is doubtful.** Every word carries its confidence, that of its weakest letter. A word below 0.8 is marked for checking.

The app (`server/`) keeps the page, serves it to devices that were let in, takes corrections, and makes the downloads.
