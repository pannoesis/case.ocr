# Results

30 December 2026. CER is the share of letters read wrong, WER the share of words. Spaces and punctuation count. The exact rules are at the top of
[`score.py`](../../benchmark/score.py).

The figures for CaseOCR on the official test belong to the released weights, `weights-v1`. The experiments on the length of the letter model's runs and the tests on
whole pages were made on 28 December with the reader one step earlier, before the office typefaces.

## The official Fidel test, 18,011 lines

All errors divided by all letters or words (*micro* average), as most authors report it.

<!--FULL-->
| CER / WER, % | Parameters | Handwritten | Typed | Synthetic |
|---|---|---|---|---|
| *Read and scored here* | | | | |
| **CaseOCR** | 1.4 M | 12.1 / 29.8 | 3.3 / 4.8 | 2.5 / 4.9 |
| CaseOCR without letter model | 1.4 M | 14.3 / 38.4 | 3.4 / 4.8 | 2.5 / 4.9 |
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
<!--/FULL-->

![Letters read wrong, by system](figures/systems.svg)

How to read this table:

- **Quoted figures were not repeated by us.** Systems saw different training data (our reader also saw drawn lines, our letter model other Amharic
  text), and the cleaning of text before scoring differs. A gap of a point can come from that alone.
- <sup>a</sup> **PP-OCRv6** was scored without blank pictures (some labels belong to a picture that shows nothing). On the 17,831 pictures that are not blank by our
  count, CaseOCR's CER is 11.75 % handwritten, 2.98 % typed and 0.65 % synthetic.
- **Compact Amharic OCR** is by Lucia Yen Wanchi and Boniface Chukwuemeka Godwin (WiML at NeurIPS 2026). A [later version](https://neurips.cc/virtual/2026/180630)
  reports 7.90 % over all lines and 17.95 % on handwriting, as means over lines; ours are 6.10 % and 12.12 %.
- **CNN-BiLSTM with letter trigrams** is a Stanford course project and, like this work, joins a letter model to a CTC reader.
- **Indra as published** got the same cut and straightened lines as our reader. The better of its two modes is shown.
- **Tesseract** 5.3.4 uses its best Amharic model in single-line mode. It is made for print.

On handwriting this is the lowest error we found reported on the released files, last looked up on 30 December 2026. On typed text PP-OCRv6 is slightly better than CaseOCR.

### The figures in the dataset's paper

<sup>b</sup> The [paper](https://doi.org/10.1007/s10032-026-00593-7) reports 11.0 % on handwriting and 1.0 % on typed and synthetic text for a tuned Surya
model. We quote these figures from its [preprint](https://www.researchsquare.com/article/rs-8118465/latest.pdf) and keep them apart, because they were not
measured on the files that are public today:

| | In the paper | In the released files |
|---|---|---|
| Typed test lines | 15 % of 28,303, about 4,250 | 5,924 |
| Synthetic test lines | 15 % of 60,000, about 9,000 | 6,052 |
| Writers of test lines who are also in the training part | none | all 413 |

A second sign: 105 synthetic test pictures in the released files are blank, while their labels hold whole sentences. A system that has not seen the
labels cannot get below about 1.8 % there, and the paper's figure is 1.0 %. The scoring differs too: the paper puts punctuation in one form first.

This says nothing against the paper's result; it only means the two tests are not the same. We found no public copy of the tuned model of the paper, so we could
not run it. An independent tuning of the same model, scored on the released files, is reported at 17.4 % on handwriting. A fair answer needs new pages, by
writers outside the dataset, read by every public system. That is the next test we plan.

### Means over lines, with intervals

± is half of the 95 % interval, drawn over source pages.

<!--MACRO-->
| | Lines | CER, mean over lines | WER, mean over lines | Lines without any mistake |
|---|---|---|---|---|
| CaseOCR, handwritten | 6,035 | 12.21 ± 0.81 | 29.61 ± 0.96 | 7.9 |
| CaseOCR, typed | 5,924 | 3.40 ± 0.67 | 4.80 ± 0.81 | 83.1 |
| CaseOCR, synthetic | 6,052 | 2.76 ± 0.31 | 5.90 ± 0.36 | 60.9 |
| CaseOCR, all | 18,011 | 6.14 ± 0.37 | 13.48 ± 0.50 | 50.5 |
| CaseOCR without letter model, handwritten | 6,035 | 14.44 ± 0.80 | 38.58 ± 0.94 | 2.6 |
| CaseOCR without letter model, typed | 5,924 | 3.45 ± 0.68 | 4.78 ± 0.81 | 83.3 |
| CaseOCR without letter model, synthetic | 6,052 | 2.77 ± 0.32 | 5.91 ± 0.37 | 61.0 |
| CaseOCR without letter model, all | 18,011 | 6.90 ± 0.38 | 16.49 ± 0.55 | 48.7 |
| Indra as published, handwritten | 6,035 | 67.87 ± 0.43 | 99.77 ± 0.35 | 0.0 |
| Indra as published, typed | 5,924 | 5.05 ± 0.67 | 11.11 ± 0.76 | 29.1 |
| Indra as published, synthetic | 6,052 | 6.98 ± 0.37 | 18.96 ± 0.68 | 27.2 |
| Indra as published, all | 18,011 | 26.75 ± 0.69 | 43.45 ± 0.96 | 18.7 |
| Tesseract, handwritten | 6,035 | 84.16 ± 0.56 | 107.07 ± 0.53 | 0.0 |
| Tesseract, typed | 5,924 | 8.25 ± 0.65 | 23.39 ± 0.74 | 2.8 |
| Tesseract, synthetic | 6,052 | 11.31 ± 0.43 | 27.70 ± 0.75 | 1.7 |
| Tesseract, all | 18,011 | 34.71 ± 0.82 | 52.88 ± 0.94 | 1.5 |
<!--/MACRO-->

### Unseen writers and new text

In the released files all writers of the test also wrote training lines, and many sentences occur in both parts
([more](data.md#what-was-held-back)). So we looked at two harder parts of the test: lines by 38 writers of whom our reader was shown nothing, and
lines that share no run of 18 letters with any training line.

<!--NEW-->
| CaseOCR on | Lines | CER, mean over lines | WER, mean over lines |
|---|---|---|---|
| all handwritten lines | 6,035 | 12.21 ± 0.81 | 29.61 ± 0.96 |
| writers its reader never saw | 531 | 12.10 ± 3.14 | 31.13 ± 3.67 |
| handwritten lines with new text | 4,460 | 12.52 ± 0.93 | 29.95 ± 1.08 |
| all typed lines | 5,924 | 3.40 ± 0.67 | 4.80 ± 0.81 |
| typed lines with new text | 1,638 | 3.31 ± 0.98 | 4.89 ± 1.14 |
<!--/NEW-->

The differences lie within the intervals: the result does not rest on known hands or remembered sentences.

## What each step brought

All steps read the same official test lines. The network has the same size throughout.

![What each step brought](figures/ladder.svg)

<!--LADDER-->
| CER, mean over lines, % | Handwritten | Typed | Synthetic |
|---|---|---|---|
| Indra as published | 67.79 | 5.08 | 7.00 |
| + drawn lines | 34.78 | 4.61 | 3.16 |
| + real lines | 16.49 | 3.66 | 2.81 |
| + damaged copies, longer training | 14.41 | 3.50 | 2.71 |
| + receipts, cards, contracts | 14.38 | 3.50 | 2.69 |
| + office typefaces | 14.44 | 3.45 | 2.77 |
| + letter model = CaseOCR | 12.21 | 3.40 | 2.76 |
<!--/LADDER-->

## What the letter model adds

The same readings of 1,500 handwritten test lines, decoded with letter models that weigh longer and longer runs of letters.

![Context of the letter model](figures/context.svg)

<!--ORDERS-->
| Length of the runs | none | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Bits for each letter |  | 7.89 | 6.23 | 4.82 | 4.10 | 3.44 |
| CER, % | 14.69 | 14.74 | 14.58 | 13.60 | 12.99 | 12.52 |
| WER, % | 38.52 | 38.48 | 38.06 | 34.25 | 31.80 | 29.97 |
<!--/ORDERS-->

Runs of one or two letters bring nothing. From three on, each further letter lowers both the bits needed to predict Amharic and the errors in reading
it. Word errors fall by 22 % in all, and the curve has not flattened at five: a stronger language model is a promising next step.

## Learning

![Errors during the long training](figures/learning.svg)

*Real test lines during the training with damaged copies (1.8 hours, one laptop graphics card), without the letter model. A fixed sample of the
test was watched, never used to stop or choose.*

## Whole pages

These tests are smaller and were scored by letters read right, spaces aside. None of the pages was used for training.

| 30 pages: public forms and real handwriting | Indra as published | CaseOCR |
|---|---|---|
| Clean pages (12) | 96.5 % | **99.31 %** |
| The same as phone photos (6) | 52.4 % | **98.00 %** |
| The same as worn copies (6) | 90.3 % | **94.04 %** |
| Sheets of Amharic handwriting (6) | 11.3 % | **94.47 %** |

| 99 typed pages from 18 offices the reader had never seen | Indra as published | CaseOCR |
|---|---|---|
| Amharic | 91.2 % | **98.91 %** |
| English | 99.1 % | **99.6 %** |
| Figures | **98.4 %** | 98.24 % |
| Punctuation | **90.6 %** | 90.2 % |

Harder pages, made by program: crumpled print 98.1 %, curled 98.6 %, folded 97.9 %, small pictures from chat apps 93.6 %, faxes 92.7 %, photographed
handwriting 91.6 %. A page takes one to five seconds on a laptop's processor.
