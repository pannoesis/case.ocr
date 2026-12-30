# Training

Everything that made the Amharic reader, the line finder, the gate and the letter model. It ran on one laptop: an NVIDIA RTX 3060 with 6 GB, 16
threads and 32 GB of memory. Run every command from the top of the repository.

| Folder | |
|---|---|
| `recogniser/` | The reader and the gate: drawn lines, real lines, damage, training, export |
| `finder/` | The line finder: whole drawn papers, what happens to them, training |
| `language/` | The letter model and the text it learns from |
| `labels/` | Which real lines carry their own label; single letters, words and figures cut out of real handwriting |
| `fetch/` | Downloads: the Fidel lines, typefaces, text |
| `names/` | Names of people and places for the drawn forms ([where from](names/README.md)) |

`config.py` says where data, models and runs live. `CASEOCR_DATA`, `CASEOCR_MODELS` and `CASEOCR_RUNS` move them.

## Fine-tune our reader on your own lines

The shortest way to something useful. Pack your lines as `recogniser/lines.py` describes (`build_real.py` shows how, for Fidel), then:

```bash
pip install -r requirements-training.txt
bin/get-models.sh --training                     # the weights, and reader.pt, finder.pt, gate.pt
python -m training.recogniser.weights            # Indra's published reader -> data/training/indra_world.pt (it holds the characters)
python -m training.recogniser.gen serve shards 6 &                      # drawn lines, as fast as the processor can
python -m training.recogniser.train mine --hours 0.5 --shards shards --start models/reader.pt \
    --lr 7e-5 --real .5 --realfile my_lines.npz
python -m training.recogniser.export runs/mine/final.pt models/rec_ethiopic.onnx
```

The drawn lines need the data of steps 1 to 4 below.

## The whole way

**1. Fetch.** Allow about 10 GB of disk. The real lines are read straight out of the remote archives, without the drawn ones.

```bash
pip install -r requirements-training.txt && bin/get-models.sh --training
python -m training.fetch.fonts                                          # Noto's Ethiopic typefaces come from the system: fonts-noto-core
python -m training.fetch.text
for s in train test; do python -m training.fetch.fidel index $s; done
for k in handwritten typed; do python -m training.fetch.fidel get train $k 4 0; python -m training.fetch.fidel get test $k 4 0; done
python -m training.recogniser.weights                                   # Indra's reader as a PyTorch checkpoint
```

**2. Letter model.** The last command gives our released table, bit for bit, from the same text; a newer Wikipedia dump gives a slightly different one.

```bash
python -m training.language.corpus fidel forms values odd web wiki
python -m training.recogniser.clean_text                                # what the drawn lines may say: nothing that the test says
python -m training.language.lm_make models/lm_ethiopic.npz 5 2 fidel forms values odd web wiki
```

`lm_ethiopic.json` holds how the model is weighed against the reader, and is fitted on held-back writers. Take the released one.

**3. Handwriting to draw with.** Any Amharic reader can check the labels. Ours is `models/reader.pt`; the first time we used an earlier one of our own.

```bash
python -m training.labels.clean score models/reader.pt && python -m training.labels.clean sort
python -m training.labels.letters cut models/reader.pt && python -m training.labels.letters pack
python -m training.labels.words cut models/reader.pt && python -m training.labels.words pack data/training/words
python -m training.labels.digits
```

**4. Packed lines.** One writer in twelve is held back here. Checkpoints are chosen on those writers, never on the official test.

```bash
python -m training.recogniser.build_real 8 damaged                      # eval_newwriter.npz, eval_worn.npz: writers never trained on
python -m training.recogniser.build_full data/training/full_real.npz 8  # every real line, clean and damaged: 1.7 GB
python -m training.recogniser.others make data/training/gate_train.npz 200000 6 1
python -m training.recogniser.others make data/training/gate_held.npz 20000 6 2 held
python -m training.recogniser.keep                                      # lines in other languages, mixed into training
```

**5. The reader.** Keep the line maker running beside it. Each run goes on from the one before.

```bash
OCR_WORN=.35 python -m training.recogniser.gen serve shards 8 &
python -m training.recogniser.train long --hours 1.8 --shards shards --lr 6e-4 --real .5 --keep .1
# stop the maker; start it again with OCR_WORN=.35 OCR_SLIPS=.1 OCR_CONTRACTS=.2
python -m training.recogniser.train papers --hours 1.5 --shards shards --lr 3e-4 --real .5 --keep .1 --start runs/long/best.pt
python -m training.recogniser.score runs/papers/best.pt
python -m training.recogniser.export runs/papers/best.pt models/rec_ethiopic.onnx
```

Before `long`, our reader had one earlier hour on drawn lines and short trials with real ones. `long` can start from Indra's reader; give it an hour more.

**6. The gate and the finder.**

```bash
python -m training.recogniser.gate train 10
python -m training.recogniser.gate export runs/gate/gate.pt models/gate_ethiopic.onnx

for n in 0 1 2 3 100 101; do python -m training.finder.sheets words $n; done; python -m training.finder.sheets words join
python -m training.finder.sheets papers 400; python -m training.finder.net weights; python -m training.finder.feed val
python -m training.finder.train find --hours 2 --workers 5
python -m training.finder.net export runs/find/best.pt models/det_ethiopic.onnx
```

## What cannot be repeated from here

The released reader had one more step after `papers`: about an hour and a half at a small learning rate, with letter pictures of proprietary typefaces
used in public offices, and printed lines from documents those offices publish. We may not pass these on, so neither they nor the code for them
are here. On the official test this step changed little: 14.38 to 14.44 % on handwriting and 3.50 to 3.45 % on typed lines, both without the letter
model. Steps 1 to 5 therefore lead to a reader of about the same quality, not to the same file.

Training is not repeatable to the bit: the drawn lines differ on every run.

## How we know this code is the code that was used

It was tidied for release. Before that we checked, against the original:

- the line generator and the paper generator give the same pictures and labels for the same seeds;
- `export.py` and `gate.py` turn our checkpoints into files that answer exactly as the released ones;
- `lm_make.py` gives the released letter model, bit for bit;
- the reader's and the finder's trainers run, save and export. They were rewritten for clarity and tried for minutes, not for the full hours.
