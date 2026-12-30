# Data

## What was used

| Source | What for | Size used | Licence |
|---|---|---|---|
| [Fidel dataset](https://huggingface.co/datasets/upanzi/fidel-dataset), images of real lines | Training the reader | 34,820 handwritten and 22,418 typed lines, 413 writers | CC BY 4.0 |
| The same, transcriptions | Training the reader and the letter model | 90,347 lines for the letter model | CC BY-NC-SA 4.0 |
| Letters cut out of the Fidel training images | Drawing handwritten lines | 24,599 letters, 373 writers | CC BY 4.0 |
| [Amharic Wikipedia](https://dumps.wikimedia.org/amwiki/), 1 December 2026 | Letter model, text of drawn lines | 218,206 lines | CC BY-SA 4.0 |
| [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), `amh_Ethi`, test part | Letter model, text of drawn lines | 220,000 lines | ODC-By 1.0 |
| Forms, receipts, names and amounts written by our own code | Letter model, drawn forms | 60,000 lines | our own |
| Printed lines and letter pictures from documents that Ethiopian public offices publish | The last, short step of training the reader | | not ours to pass on; not in this repository |
| About 70 Ethiopic typefaces | Drawing printed lines | | free to redistribute or open source, each under its own terms |
| [Indra OCR](https://github.com/datalab-to/indra-ocr) model | Starting weights | 1.4 M parameters | AI Pubs Open RAIL-M, modified ([text](../../models/INDRA-MODEL-LICENSE.txt)) |

The transcriptions allow non-commercial use only. That fits research; a commercial product would need another agreement or other data.

No outside OCR service was used to make training labels, and no person's private paper was used for training.

## What is not in this repository

The datasets. [Scripts](../../training/README.md) fetch them from their own pages. The trained models are in the
[release](../../models/README.md). For the test, the repository holds what the systems read (`benchmark/predictions`), listed by file name;
the true text comes from the dataset itself, under its licence.

## Synthetic lines

Real labelled lines are few, so most lines the reader sees are drawn: about 375,000 different ones in the long training. The program in short:

1. A text: a sentence, a name, an address, an amount, a date in the Ethiopian or the Gregorian calendar, a form's question and answer.
2. A hand or a typeface: single letters of one writer set side by side with that writer's spacing, or one of the typefaces.
3. A place: a blank page, a dotted line, a box, a table cell, a stamp over the end of a word.
4. A life: folds, curl, shadow, thin toner, copies of copies, a phone camera at an angle, JPEG.

The text of forms uses invented names and numbers.

## What was held back

- **The official test part of Fidel**, 18,011 lines. It was never trained on and never used to choose a model.
- **One writer in twelve** of the training part. Models and settings were chosen on these writers only. The dataset's paper describes a split by writers,
  but in the released files all 413 writers of the test also appear in the training part; the test lines of our held-back writers are therefore
  [scored separately](results.md#unseen-writers-and-new-text).
- **Text shared between the two parts.** Many sentences in the dataset were copied out by several people, so a test sentence can also stand in
  the training part in another hand: 26 % of the handwritten and 72 % of the typed test lines share a run of 18 letters with it. The letter model
  was trained without such lines. The reader was not, as the split is the dataset's own, so [the results](results.md) also give the figures
  for lines with new text alone.

## Citation

The Fidel dataset: Chamisso, Guda, Adego, Sagbo, Ashungafac and Gueye, *Fidel: A Large-Scale Sentence Level Amharic OCR
Dataset*, 2025.
