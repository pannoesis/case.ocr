# The language problem

Amharic is written in the Ethiopic script, or Fidel. Recognition of Latin print is close to solved; this script brings problems that more
pixels do not solve.

**One consonant, seven shapes.** A letter stands for a consonant and a vowel together. ለ is *lä*, ሉ *lu*, ሊ *li*, ላ *la*, ሌ *le*, ል *lə*,
ሎ *lo*. The consonant is the body of the letter; the vowel is a small change to it, a longer leg, a ring, a stroke. In handwriting that small
change is the first thing to go. The training text of the Fidel dataset holds 260 different letters, and 118 of them are needed to cover 95 %
of the text. A Latin reader learns 26, twice.

**Letters that sound alike.** Amharic no longer tells ሀ, ሐ and ኀ apart in speech, nor ሰ and ሠ, አ and ዐ, ጸ and ፀ. Writers choose either:
ፀሐይ and ጸሀይ are the same word, *sun*. An error rate counts one of them as wrong, though every reader would accept it.

**Long words, many forms.** Amharic is Semitic: roots are three or four consonants, vowels move between them, and prefixes and suffixes carry
what English puts in separate words. ከቤታቸው is one word for *from their house*. Most word forms are rare, so a word list helps little: of the
74,288 handwritten words in the test, 9,441 never occur in 112,716 lines of training text. This is why the language model here works on
letters and not on words.

**Little to learn from.** English readers train on millions of written lines. For Amharic the largest open set of real handwriting is the
Fidel dataset with about 35,000 lines for training. Any method for African scripts has to work at this size, or smaller.

These four points shape everything on the [method](method.md) page, and the [error analysis](errors.md) measures each one.
