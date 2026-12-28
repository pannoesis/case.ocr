# The app's routes

Start `bin/start.sh`, stop `bin/stop.sh`, let a device in `bin/approve.sh CODE` (alone it lists who waits, who was let in and has not come yet, and who is in; `bin/approve.sh out NUMBER` shuts one out, `bin/approve.sh out all` everyone, also those not come yet). The page's files lie in `web/`; `/` gives `web/index.html`, and so does any address without a dot. The reader is the one line in `reader.conf`. The app's name is `NAME` in `server/config.py`.

Every refusal is JSON `{error: "words for the person"}`. POST and DELETE need the page's own Origin (a browser sends it). The page may use no inline script, no `style="..."` in HTML and nothing from another site; `element.style.x = ...` is allowed.

| Route | Answer |
|---|---|
| `GET /api/me` | `{device, name, reader:{name,id}, visitor, limits:{file, pages, hours, kinds}}`; `name` is the app's. Without a key: 401 `{error, name, open}`. `reader.name` is empty until it is loaded |
| `POST /api/visit` | Only when the app is open to visitors (`OCR_OPEN=1`): `{ok}` and the cookie of a new visitor, whose papers nobody else can find. 429 after too many from one address |
| `GET /api/samples` | `{samples:[{id, title, note}]}`; `GET /api/samples/<id>/picture` is a small JPEG |
| `POST /api/samples/<id>` | `{id}`: a copy of that sample among the caller's own papers |
| `POST /api/pair` | `{code, wait, minutes}`; 429 after too many |
| `GET /api/pair/<wait>` | `{ok:false}` while it waits, `{ok:true}` and the cookie when let in, 410 when the code has ended |
| `GET /api/papers` | `{papers:[entry]}`, newest first |
| `POST /api/papers?name=` | file as body, `{id}`; 413 too large, 429 many waiting, 507 no room |
| `GET /api/papers/<id>` | the entry, and `pages`: `{"1": {status, unsure, unread, fixed}}` for every page that is read |
| `DELETE /api/papers/<id>` | `{ok:true}` |
| `POST /api/papers/<id>/name` | `{name}` in, `{ok, name}` out |
| `GET /api/papers/<id>/pages/<n>` | the page, or `{wait:true, reading}`; 409 `{error}` when the file could not be read |
| `GET /api/papers/<id>/picture/<n>?w=` | JPEG as the reader saw it. Widths 240, 480, 800, 1200, 1600, 2200, rounded up; without `w` the largest (longest side up to 3000) |
| `GET /api/papers/<id>/original/<n>?w=` | JPEG as handed in; there before the page is read |
| `POST /api/papers/<id>/pages/<n>/fix` | `{block, run, word?, text}` in, `{ok, page}` out: the whole page with the correction in. `{block, run, as}` instead says of a whole piece that it is no word: `as` is `signature` or `nothing`. `{block, run?, word?, wrong: true}` marks a word, a piece or a whole question as wrong without a correction; `false` takes the mark away |
| `DELETE` the same | `{block, run, word?}`; without `word` the whole run goes back to what was read |
| `GET /api/papers/<id>/export?as=&marks=` | txt, md, json, docx, xlsx or pdf; 409 when nothing is read yet |
| `GET /api/events` | server-sent events without a name (`onmessage`); each is an entry, or `{id, gone:true}`. After a break ask for the list again |

**Entry**: `{id, name, added, count, done, error, busy, kind, stage, unsure, unread, words, fixed, failed, now}`. `now` is the page being read, 0 when none of this paper is. `added` is an ISO time, `kind` is `pdf`, `picture` or empty, `stage` is opening, waiting, reading, read or failed, `failed` counts pages that could not be read.

**Page**: as the reader gives it (n, status, message, width, height, words, unsure, unread, sure, turned, levelled, cut_out, own_text, seconds, reader, blocks), and:
- `fixed`: how many runs were corrected. words, unsure, unread and sure count the page with its corrections.
- every block has `block`, every run `run`: the two numbers a correction needs. A run is counted inside its block: number, label, second, answer, options for a field; cell after cell for a table.
- every run has `at`: `[left, right]` of each word, in the same places as `box`.
- a word is `[text, sure]`; a corrected one `[text, 1, what was read]`. Taken out, its text is empty and it keeps its number.
- a corrected run has `fixed: true` and `read`, its text before.
- a run that a person called a signature or not writing has `as`, no words, `fixed: true` and `unread: false`. What the reader itself holds for a signature on its line has `sign: true`; neither is counted in unsure or unread.
- `amounts`: null, or `{cols, rows}`: the lines outside tables and questions that end in an amount, when there are three or more. A cell is a list of `[block, run, first word, last word + 1]`. The Tables view and the Excel sheet "Amounts" are made from it.
- `straightened`: `[a, b]` when the lines still leaned after the reader had made the page flat. At height y of H a line climbed by a + b (y / H - 0.5); picture and boxes are moved together, so everything given here is level.
- blocks are put in order before they are kept (`server/settle.py`): a line holds only pieces that stand at one height, a piece given twice is kept once, a dotted or dashed rule is not writing, and a small second label under a question is that question's `second`.
- a page with status `failed` has no blocks and width 0; its picture is the one handed in.
