# What this is built on

| Part | Made by | Licence | How it is used |
|---|---|---|---|
| [Indra OCR](https://github.com/datalab-to/indra), the engine | Datalab | Apache 2.0 | Installed as a library; not copied here |
| Indra OCR, the published models | Datalab | AI Pubs Open RAIL-M (modified), text in `models/INDRA-MODEL-LICENSE.txt` | Read every script except Ethiopic, unchanged |
| Amharic models (reader, line finder, script gate, letter model) | Pannoesis | Trained starting from, or beside, Indra's models. What derives from them stays under Indra's model licence | Not in this repository yet |
| [Fidel dataset](https://huggingface.co/datasets/upanzi/fidel-dataset), images | Upanzi Network | CC BY 4.0 | Training; six test lines in `docs/research/examples`; single letters of it make up the handwriting on the sample papers |
| The same, transcriptions | the same | CC BY-NC-SA 4.0 | Training and scoring; not copied here except the six lines shown as examples |
| [Amharic Wikipedia](https://dumps.wikimedia.org/amwiki/) | its writers | CC BY-SA 4.0 | Text for the letter model and for drawn lines; not copied here |
| [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | Hugging Face | ODC-By 1.0 | The same |
| [Tesseract](https://github.com/tesseract-ocr/tesseract) | its authors | Apache 2.0 | Run for comparison; its readings are in `benchmark/predictions` |
| ONNX Runtime, OpenCV, NumPy, Pillow, pypdfium2 | their authors | open source | Libraries |
| Typefaces in `web/fonts` | Noto Serif Ethiopic, Abyssinica SIL, Lato | SIL Open Font License 1.1 | Cut down and renamed, see `web/fonts/LICENCES.txt` |

## Limits that come with Indra's models

The model licence does not allow use by an organisation that:

- had more than US$20 million in revenue in the year before,
- has raised more than US$20 million in total, or
- offers a product or service that competes with Datalab's own.

A commercial licence is available from Datalab (https://www.datalab.to/). Anyone planning to sell this product, above all
as a general document-reading service, should settle that licence first, or replace the parts that derive from Indra.

The papers in `samples` and `tests/real` are invented, apart from the crumpled notes, which show lines of the Fidel dataset (CC BY 4.0, altered). No person's document is in this repository.
