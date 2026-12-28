# Error analysis

In Unicode, an Ethiopic letter is a consonant (row) plus a vowel order (column). A wrong letter can therefore be taken apart: was the
consonant read, and was the vowel? [`benchmark/errors.py`](../../benchmark/errors.py) does this for every mistake on the official test.

## Kinds of mistake

![Kinds of mistake](figures/mistakes.svg)

In handwriting, 26 % of all mistakes get exactly one half of the letter right: the consonant without its vowel, or the vowel without its
consonant. In print that share is 16 %, and there it is mostly the consonant that is misread. One mistake in six is about a space, not a letter: writers of Amharic
often leave the gap between words unclear.

3.1 % of the handwriting mistakes swap letters that sound the same (ሀ ሐ ኀ, ሰ ሠ, አ ዐ, ጸ ፀ). The most common of them is ሥ read
as ስ, 141 times. A speaker would not call these errors. A fair measure for Amharic should report them apart, and we do.

## Vowels

![Which vowel is taken for which](figures/vowels.svg)

*Handwritten lines, right consonant and wrong vowel, shown on the letter ለ. Rows: what was written.*

Most confusion lies between the first order (ä), the fourth (a) and the sixth (ə), and *u* is often taken for *ə*. These vowels differ by the
smallest changes of shape. They are also the ones that grammar can often settle, which is where a language model earns its place.

## Rare words

A language model can do harm by pulling rare words towards common ones. We tested for that by sorting the handwritten words by how often they
occur in the training text.

![Rare words](figures/rare-words.svg)

The letter model helps in every group, also with the 9,441 words that the training text never contains: 38.6 % of them are read right
without it, 43.5 % with it. It has learned how Amharic words are built, not only which words are frequent. The gap between never-seen and
frequent words is still 40 points, and that is the clearest direction for further work: morphology.

## What the numbers hide

- By our own check of a sample, about 4 % of the handwritten and 2 % of the typed lines carry the text of some other line. Such a line counts as almost
  entirely wrong however well it is read, so part of every error rate here, ours and others', is the label's.
- Brackets, quotation marks and similar signs are often labelled in more than one way.
