# Models

```bash
bin/get-models.sh              # 124 MB: what the reader needs
bin/get-models.sh --training   # and three PyTorch checkpoints, to train further
```

The script fetches our files from the release [`weights-v1`](https://github.com/pannoesis/case.ocr/releases/tag/weights-v1) and Indra's from
[its own page](https://huggingface.co/datalab-to/indra-ocr), version 1.1.0, and checks every file against `SHA256SUMS`.

| File | What it does | From |
|---|---|---|
| `rec_ethiopic.onnx` | reads Amharic, printed and handwritten, with the English and figures beside it (1.4 M parameters) | Pannoesis, trained further from Indra's `rec_world.onnx` |
| `det_ethiopic.onnx` | finds lines on damaged, bent and photographed pages | Pannoesis, trained further from Indra's `det.onnx` |
| `gate_ethiopic.onnx` | decides whether a line is ours to read | Pannoesis |
| `lm_ethiopic.npz`, `lm_ethiopic.json` | letter statistics of Amharic, and how they are weighed | Pannoesis |
| `ethiopic.json` | name and thresholds of the Amharic reader | Pannoesis |
| `reader.pt`, `finder.pt`, `gate.pt` | the same three networks as PyTorch checkpoints ([training](../training/README.md)) | Pannoesis |
| `orient.onnx`, `det.onnx`, `script.onnx`, `order.onnx` | turns the page, finds lines, tells scripts apart, orders lines | Indra, unchanged |
| `rec.onnx`, `rec_world.onnx`, `rec_cjk.onnx`, `rec_rtl.onnx` | read all other scripts | Indra, unchanged |
| `lm.npz`, `lm_world.npz`, `lm_cjk.npz`, `meta.json` | letter statistics and settings of those | Indra, unchanged |

These are the weights behind the figures in [the results](../docs/research/results.md): 12.1 % of the letters wrong on handwriting, 3.3 % on typed and 2.5 % on
synthetic lines of the official Fidel test.

## Licence

All of them are under the **AI Pubs Open RAIL-M licence (modified)** that came with Indra's models: [`INDRA-MODEL-LICENSE.txt`](INDRA-MODEL-LICENSE.txt). The Apache licence of the
code does not cover them. In short, and without replacing the text:

- You may use, change and share them. Whoever gets them from you gets the same licence, with a note of what you changed and credit to Datalab.
- **Not for** organisations with more than US$20 million in revenue in the year before or in funding, **nor for** a product or service that competes with
  Datalab's. For that there is a commercial licence from [Datalab](https://www.datalab.to/).
- The licence lists further uses that are ruled out.

The transcriptions of the Fidel dataset, from which the reader and the letter model learned, are for non-commercial use (CC BY-NC-SA 4.0).
