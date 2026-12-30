# Method

## Starting point

The base is [Indra OCR](https://github.com/datalab-to/indra-ocr) by Datalab: a chain of small networks that runs without a graphics card. It finds
lines, puts them in order, and reads many scripts. As published it reads typed Amharic fairly well and handwritten Amharic hardly at all
([results](results.md)). Its reader has 1.4 million parameters; that size is kept.

```mermaid
flowchart LR
  P[Photo or PDF] --> L[Level the page]
  L --> F[Find the lines]
  F --> G{Ethiopic line?}
  G -- no --> I[Indra's own reader,<br/>unchanged]
  G -- yes --> R[Amharic reader<br/>1.4 M parameters]
  R --> B[Beam search]
  M[(Letter model of Amharic<br/>runs of five letters)] --> B
  B --> T[Text, with a confidence<br/>for each word]
  I --> T
  T --> D[Fields, tables,<br/>reading order]
```

## 1. Teach the script from drawn lines

A line of Amharic text is set in one of about 70 typefaces, or put together from single letters that were cut out of real handwriting
(24,599 letters by 373 writers). It is then bent, blurred, faded, copied and photographed by program. After one hour on synthetic lines
alone, errors on real handwriting fall by almost half. They do not fall further: drawn handwriting is not handwriting.

## 2. Add a little real writing

The same reader goes on with real lines mixed in, half of each batch. This is the step that matters most. Ten minutes with real lines do
more than any change to the network or its settings; [the results](results.md#what-each-step-brought) show each step.

## 3. Damage the real lines too

Paper in an office is folded, stamped, copied and photographed at an angle. Every real line is used twice, clean and damaged. In one round of
experiments this lowered errors on worn typed lines from 6.6 % to 5.3 %, with nothing lost on clean ones.

## 4. Let the language decide the close calls

The reader gives a few candidates for every position. A letter model of Amharic, trained on about 590,000 lines, says which sequence of letters is
likely. A beam search joins the two:

```
score(text) = log P(ink | text)  +  0.5 · log P(text)  +  2 · length
```

Three rules keep the language model from inventing:

- **Only when in doubt.** If the reader's mean certainty for a line is above 0.97, its answer stands.
- **Only what the ink allows.** A letter that the reader gives less than 0.3 % is never tried.
- **No opinion on facts.** Digits, Latin letters and Ge'ez numerals are all equally likely to the model, so it cannot turn an amount, a date
  or a plate number into a more usual one.

It predicts letters, not words, so it can support a word it has never seen. [The error analysis](errors.md#rare-words) confirms that it does.

## 5. Never trade one language for another

Fine-tuning a multilingual reader on Amharic destroys what it knew. We measured it: on lines in other scripts the error rate went from 8.0 % to
38.5 %, although one training line in ten was in another language.

![Error on other scripts](figures/forgetting.svg)

So the Amharic reader is a file of its own, and a small gate decides line by line which reader is asked. The published reader is not touched.
On eleven test pages in other languages the output is the same, byte for byte, as that of Indra as published. The same design can take a
third and a fourth language: each brings its own reader and letter model, and none can damage another.

## 6. Say what is uncertain

Each letter gets a probability of being right, fitted on writers held back from training. It combines the reader's peak, the certainty of the
whole line, and how well the letter fits its neighbours in Amharic. A word is as sure as its least certain letter, and words under 0.8 are marked
for a person to check.

## 7. Office typefaces, last

Much of what offices print is set in a few proprietary typefaces that no free collection has. A last hour and a half at a small learning rate used letter
pictures and lines from published office documents in those typefaces. On the Fidel test it changes little ([ladder](results.md#what-each-step-brought)); it was
made for office paper. The material is not ours to pass on, so this one step is [not in the training code](../../training/README.md#what-cannot-be-repeated-from-here).

## What did not help

- Thirteen changes of learning rate, batch size, share of real lines and strength of augmentation: none beat the starting settings.
- A reader five times larger (7.2 M parameters): level with the small one once the letter model is added, and about five times slower.
- Two readers voting: no gain worth the time.
