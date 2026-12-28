# Reproduce it

Everything on these pages can be recomputed from files that anyone can download. Three levels, from a minute to an evening.

## 1. Check the scores (one minute, no models)

The repository holds what each system read. Fetch the true text from the dataset's page and score:

```bash
# from https://huggingface.co/datasets/upanzi/fidel-dataset: test_labels.csv and train_labels.csv
python3 benchmark/score.py test_labels.csv benchmark/predictions/*.tsv --train train_labels.csv
```

`score.py` is one file and needs only Python. Its first lines define every figure: what counts as an error, how lines are averaged, and
how the interval is drawn. To score another system, write a file with one line for each picture (file name, tab, text) and add it to the command.

## 2. Redo the error analysis and the figures

```bash
pip install rapidfuzz matplotlib
python3 benchmark/errors.py test_labels.csv benchmark/predictions/case-ocr.tsv --train train_labels.csv
python3 benchmark/plots.py            # draws docs/research/figures from benchmark/results
```

## 3. Read the test again

This needs the trained weights, which will be released soon (see [models/README.md](../../models/README.md)). With them in `models/`:

```bash
pip install -r requirements.txt
python3 benchmark/read_lines.py FOLDER_OF_LINE_PICTURES > mine.tsv
python3 benchmark/score.py test_labels.csv mine.tsv
```

## The other systems

| System | Version and settings |
|---|---|
| Tesseract | 5.3.4, `tessdata_best` model `amh`, `--psm 7`, a margin of 12 pixels added, 200 dpi |
| Indra as published | the multilingual reader with its own letter model at the published settings, on the same cut lines as ours |
| Compact Amharic OCR | figures as published by its author, not run again by us |

## Machine

Training: one laptop, NVIDIA RTX 3060 with 6 GB. The long training took 1.8 hours and the last one 1.5. Reading: the processor of the same laptop.
