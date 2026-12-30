<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/logo-dark.svg">
    <img src="docs/brand/logo-light.svg" alt="CaseOCR" width="300">
  </picture>
</p>

<h3 align="center">Data-Efficient Language-Aware OCR for Handwritten and Printed Amharic Documents</h3>

<p align="center">
  <a href="https://documents.pannoesis.com"><b>Try it</b></a> &nbsp;·&nbsp;
  <a href="docs/research/results.md">Results</a> &nbsp;·&nbsp;
  <a href="docs/research/method.md">Method</a> &nbsp;·&nbsp;
  <a href="docs/research/data.md">Data</a> &nbsp;·&nbsp;
  <a href="docs/research/reproduce.md">Reproduce</a>
</p>

![A handwritten letter beside its reading](docs/screens/desk.png)

**State of the art on Amharic handwriting, with 1.4 million parameters.** CaseOCR reads handwritten and printed Amharic with a small recognition model and a
language model of the script. On the 6,035 handwritten lines of the official Fidel test it gets 12.1 % of the letters wrong. The open model it
started from gets 67.5 % wrong. The next best published result on the same files is 12.8 %. It reads English as well: 99.6 % of the letters right on
99 office pages. The reader is a small fraction of the size of the others whose size is known. It runs on an
ordinary laptop without a graphics card.

**Everything is open:** the [trained weights](https://github.com/pannoesis/case.ocr/releases/tag/weights-v1), the [training code](training/README.md),
the app, the predictions and the evaluation. The code is under Apache 2.0. The weights derive from Indra OCR and keep its licence,
[which limits their use](#credits-and-terms).

## The problem

**Most of what Africa has written down cannot be read by a machine.** It is in court files and clinic registers, land records and school
reports, letters, ledgers and receipts: on paper, often by hand, in languages and scripts that common tools do not support. It is not on the
internet, so it is in no search index, no dataset and no language model.

This has a cost at every level. A citizen travels to a counter because a record cannot be looked up. An office types the same page three times.
A researcher cannot count what was never digitised. And as language models become the way people reach knowledge, languages whose written
record stays on paper are represented by the little that happens to be online. The shortage of African-language data is in large part a
shortage of *reading*: the text exists, and nothing can turn it into text.

Amharic shows the problem clearly. It has tens of millions of speakers, a script of its own, and an administration that has run on paper for more
than a century. Yet on Amharic handwriting a widely used open reader, Tesseract, gets 83 % of the letters wrong.

## The research question

> How well can a small model learn to read a low-resource African language, if knowledge of the language does part of the work?

This is a question about language as much as about images. In the Ethiopic script a letter is a consonant and a vowel in one sign, and
handwriting blurs exactly the small strokes that carry the vowel. What the ink leaves open, the language can often settle. The project studies
how much: which mistakes come from the script, what a letter model of Amharic repairs, and how few real examples are enough.

## What is new here

1. **A language model inside the reader, with limits.** Joining a letter model to a reader is a known idea. Here it weighs runs of five letters, and
   it is held back where it could do harm: it cannot change digits,
   amounts or codes, and it stays silent where the reader is sure. It lowers word errors on handwriting from
   38.4 % to 29.8 %.
2. **It helps rare words too.** Words that never occur in the training text are read right more often with it (43.2 %) than without
   it (38.2 %), as it learns how Amharic builds words and not only which are common.
3. **Real data used sparingly.** One hour on drawn lines halves the errors on handwriting; ten minutes more with real lines mixed in halve them again.
   All training ran on one laptop.
4. **No language is lost.** Fine-tuning the multilingual base on Amharic raised its errors on other scripts from 8 % to 38 %. Here
   Amharic has its own reader behind a gate, so every other language is read exactly as before. The next language can be added the same way.
5. **Errors measured in the terms of the script:** consonant, vowel order, letters that sound alike, rare words.

## Results

The official test part of the [Fidel dataset](https://huggingface.co/datasets/upanzi/fidel-dataset): 18,011 lines, never used for training or for
choosing a model. CER is the share of letters read wrong, WER the share of words.

<!--RESULTS-->
| CER / WER, % | Parameters | Handwritten | Typed | Synthetic |
|---|---|---|---|---|
| *Read and scored here* | | | | |
| **CaseOCR** | 1.4 M | 12.1 / 29.8 | 3.3 / 4.8 | 2.5 / 4.9 |
| Indra as published | 1.4 M | 67.5 / 99.1 | 5.0 / 11.1 | 6.5 / 17.4 |
| Tesseract 5.3.4 | – | 83.1 / 105.0 | 8.1 / 23.4 | 10.2 / 25.2 |
| *Reported by others on the same released files* | | | | |
| [PP-OCRv6 medium, tuned](https://github.com/robavelii/amharic-ocr) <sup>a</sup> | – | 12.8 / – | 2.8 / – | 0.2 / – |
| [Compact Amharic OCR](https://huggingface.co/Beeface/amharic-fidel-ocr-student) | 24.5 M | 17.2 / 44.9 | 4.0 / 6.4 | 2.9 / 6.0 |
| [Surya, tuned independently](https://huggingface.co/kiyam/surya-fidel-amharic) | 470 M | 17.4 / 40.3 | 4.0 / 6.7 | 2.6 / 5.3 |
| [CNN-BiLSTM with letter trigrams](https://github.com/cademasu/amharic-ocr) | – | 36.5 / 72.6 | – | – |
| *Reported in the dataset's paper, on other test lines* <sup>b</sup> | | | | |
| [Surya, tuned by the dataset's authors](https://doi.org/10.1007/s10032-026-00593-7) | 470 M | 11.0 / 33.0 | 1.0 / 2.0 | 1.0 / 2.0 |
| [DocTR CRNN, dataset's authors](https://doi.org/10.1007/s10032-026-00593-7) | – | 14.9 / 42.3 | 2.1 / 8.1 | 7.1 / 21.0 |
<!--/RESULTS-->

<sup>a</sup> Without the test pictures that are blank. Without them CaseOCR has 11.8 % handwritten, 2.9 % typed and 0.7 % synthetic.
<sup>b</sup> The paper that introduced the dataset used a different division of it, with other numbers of test lines, and leaves out punctuation
differences. These figures cannot be compared line by line with the rest ([why](docs/research/results.md#the-figures-in-the-datasets-paper)).

![Letters read wrong, by system](docs/research/figures/systems.svg)

On handwriting this is the lowest error we found reported on the released files when we last looked, on 30 December 2026. The paper reports 11.0 % on its own test
lines, with a model over 300 times larger. On typed text CaseOCR is good but not the best. Figures of others are quoted, not repeated by us, and
training data and scoring differ in details.

All writers of the test also wrote lines of the training part. On 38 writers whose hand our reader never saw, the error is about the same. The
intervals, this split, and whole-page tests: **[docs/research/results.md](docs/research/results.md)**.

### Examples

Six lines from that test, drawn at random (four handwritten, two typed), not chosen. Differences from the true text are in **bold**.

<!--EXAMPLES-->
![Line 1](docs/research/examples/line-0.jpg)

| | |
|---|---|
| CaseOCR | **ገላን** ቄሳር ፣ **ዛን** **ወደል** ቦካሳ **በአስራ** ሦስት ዓመት የሥልጣን ዘመናቸው |
| Tesseract | **1]ሣነ** **ዌሓር** **ገ** **ቫነ** **ሰጩ** **/ካካ** **ጆአኳ** **ሠኣኙን** **ማ%ጩች፤** **የሥጫናጣነ** **\|** **ዘሀሀናፃሙ** |
| Indra as published | **ገካነ** **ቄሓc** **1** **ቫነ** **aል** **ለካካ** **ግአፖኒ** **ሠአት** **ዓዕመች** **የሥሜጣ** **H0ሀናቶው** |

![Line 2](docs/research/examples/line-1.jpg)

| | |
|---|---|
| CaseOCR | ስምምነቱን ተከትሎ ወዲያውኑ እንግሊዝ የላከችው ተቃውሞ **በአጼ** ምኒሊክና **የእንግዚዝ** |
| Tesseract | **ኀተኛ፡።ት=** **ቲጣኙሖ** **‹3%.9ሠሁኑ** **መግመሔሐዝ** **ጓዓላጦዥው** **ቂነውሞ** **4ንፄ** **ፍን** **ጊሩ** **ዓካ** **ሽማ** **ዜገ** |
| Indra as published | **j55ገን** **ተገtጵ** **መoear** **ጫግግለዝ** **ዓላጥზው** **Bውሞበን** **524,** **ኣ3ለማዜን\*** |

![Line 3](docs/research/examples/line-2.jpg)

| | |
|---|---|
| CaseOCR | **የቤተክርስቲያኒቱ** **ኅዘን** መሆኑን **ገልፀው** **የቀብራቸው** ቀን እና **ስነስርዓት** አስመልክቶና **ተያያኝ** |
| Tesseract | **ሀፎጨርአገ4#ያህሁ** **ማዘገ** **፡=ጮ-** **ማ;4ኗ8ው፦** **ፅሠመሠ** **ገሙ** **ወጋ** **“ዖና** **ያገካጾርጋችት** **\*።አኮኮ=ኦቸፃ** **ና** **ት##ኝ** |
| Indra as published | **Pocኮያt** **ነዞ3** **OoPa** **ሚaoo-** **WOU** **Ir** **7S** **Mhncos** **Ahmoanፃ** **1** **ት95ኝ** |

![Line 4](docs/research/examples/line-3.jpg)

| | |
|---|---|
| CaseOCR | መርዶክዮስና ንግሥት አስቴር ባዘዟቸው መሠረት + እንዲሁም እነሱ ራሳቸው **መጥም** |
| Tesseract | **ሥዩዶሃያ።ና** **ጫሠን** **=ጋኋጋቴር** **ኅግዘራ#ው** **መኋ** **4** **35ይ፦ሁ”** **ንጋኩኡ** **ራጓግቃታዎመ”** |
| Indra as published | **ርጸግታአና** **ሓጥwግ** **ጆላቴნ** **ገዘዩችው** **ታ** **4** **ኃጓይሁ** **ኝገት** **ራትቸልመ** |

![Line 5](docs/research/examples/line-4.jpg)

| | |
|---|---|
| CaseOCR | ይሖዋ በተሻለ ሁኔታ ሊንከባከብሽ ይችላል እንዳለቻት ተገልጿል። |
| Tesseract | ይሖዋ በተሻለ ሁኔታ ሊንከባከብሽ **ይቸላል** **እገዳለቻት** **ተገልዷል።** |
| Indra as published | ይሖዋ በተሻለ ሁኔታ ሊንከባከብሽ ይችላል እንዳለቻት ተገልጿል። |

![Line 6](docs/research/examples/line-5.jpg)

| | |
|---|---|
| CaseOCR | እየተገናኘን የቤቱን ስፔሻል ምግብ ተመግበናል። |
| Tesseract | እየተገናኘን የቤቱን ስፔሻል ምግብ **ተመግበናል፡፡** |
| Indra as published | እየተገናኘን የቤቱን ስፔሻል ምግብ ተመግበናል። |
<!--/EXAMPLES-->

## How it works

```mermaid
flowchart LR
  P[Photo or PDF] --> F[Level the page,<br/>find the lines]
  F --> G{Ethiopic?}
  G -- no --> I[Base reader, unchanged]
  G -- yes --> R[Amharic reader]
  M[(Letter model<br/>of Amharic)] --> R
  I --> D[Text, fields, tables,<br/>doubtful words marked]
  R --> D
```

The base is [Indra OCR](https://github.com/datalab-to/indra-ocr) by Datalab. The Amharic reader, the letter model, the line finder and the gate are
trained in this project. The reasoning behind each step, and what did not work, is in [the method](docs/research/method.md).

## Try it

**In the browser:** [documents.pannoesis.com](https://documents.pannoesis.com). Open one of ten sample papers or bring your own; there is no
account. Each visitor sees only their own papers, and they are deleted after 24 hours. It runs on a single computer, so it may be slow at
busy times.

**On your computer:**

```bash
git clone https://github.com/pannoesis/case.ocr && cd case.ocr
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
bin/get-models.sh            # the weights, 124 MB, each file checked
bin/demo.sh                  # http://127.0.0.1:5070
```

Without `bin/get-models.sh` the ten sample papers still open, but new ones come back empty.

The app shows a paper beside its reading, walks through the doubtful words, takes corrections, and gives text, Word, Excel, searchable PDF and
JSON.

**Single lines, from the command line:** `python3 benchmark/read_lines.py FOLDER_OF_LINE_PICTURES` prints each file name and its text.

**Check the numbers:** `benchmark/` holds every line each system read, and a scoring script that needs only Python. See
[Reproduce it](docs/research/reproduce.md).

## Weights and training

| | |
|---|---|
| [Weights](models/README.md) | Reader, line finder, gate and letter model, 48 MB; also as PyTorch checkpoints to train further |
| [Training code](training/README.md) | From the downloads to the exported files: drawn lines, damage, label checks, letter model, reader, gate, finder |
| [Fine-tune it](training/README.md#fine-tune-our-reader-on-your-own-lines) | On lines of your own, starting from our reader |

It all ran on one laptop with a 6 GB graphics card. One step cannot be repeated from here: the last, short round of training used typefaces and
documents we may not pass on. It changed the test results by less than 0.1 points, and the guide [says what it was](training/README.md#what-cannot-be-repeated-from-here).

## Limits

- Quick handwriting is still hard: three words in ten on the handwritten test have at least one mistake.
- The test has single lines from one dataset. Whole pages were tested too, but on a smaller scale.
- A long handwritten number can be wrong without being marked. Amounts and numbers need a person's eye.
- The weakest point in the language is word forms the model has never met.

## Where this is going

The aim is that any written page in an African language can become text that people can search, correct, trust and build on.

- **For language research and language models:** digitised archives, with consent and clear rights, are a source of African-language text that the web
  does not have. A reader that says how sure it is of each word makes it possible to filter what goes into a corpus.
- **For organisations:** records that can be searched and checked, and software agents that can work with files that today exist only in a cabinet.
- **For individuals:** a shopkeeper who photographs a page of the ledger and gets a table back.

The next steps, in order: a model of Amharic word structure for unseen forms; Tigrinya and Ge'ez, which share the script; then African languages
in Latin script with their own letters, where the design with one small reader for each language is meant to pay off. For each we will
publish the test, the predictions and the errors, as here.

## What is where

| Folder | |
|---|---|
| [`docs/research/`](docs/research/README.md) | The study: language, method, data, results, errors, how to reproduce |
| [`benchmark/`](benchmark/) | Predictions, scoring, error analysis, figures |
| [`reader/`](docs/research/pages.md) | From a picture to text, fields and tables |
| [`server/`](docs/API.md) | Keeps papers, keeps visitors apart, makes downloads |
| [`training/`](training/README.md) | Everything that made the models |
| [`models/`](models/README.md) | Where the weights go, and their licence |
| `web/` | The page, in plain JavaScript |
| `tests/` | `tests/run.sh` runs all that need no models |

## Credits and terms

Built on Indra OCR by Datalab. Handwriting data from the Fidel dataset (upanzi). Every source and its licence:
[docs/research/data.md](docs/research/data.md) and [THIRD_PARTY.md](THIRD_PARTY.md). The code is open under the
[Apache License 2.0](LICENSE); data and models keep their own terms.

**Before you build on the weights:** they are open to download, study, change and share, but not free of conditions. Indra's
[model licence](models/INDRA-MODEL-LICENSE.txt) rules out, among other things, use by organisations with more than US$20 million in revenue or funding, and in products that
compete with Datalab's own. The transcriptions they learned from are for non-commercial use (CC BY-NC-SA 4.0).
