"""Where the training finds its data and leaves its work. Three environment variables move everything.

CASEOCR_DATA     datasets, fonts, texts, packed lines     (default: data/training in this repository)
CASEOCR_MODELS   the published models, CaseOCR's and Indra's (default: models/)
CASEOCR_RUNS     checkpoints and logs                     (default: runs/)
"""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("CASEOCR_DATA", f"{ROOT}/data/training")
MODELS = os.environ.get("CASEOCR_MODELS", f"{ROOT}/models")
RUNS = os.environ.get("CASEOCR_RUNS", f"{ROOT}/runs")

READER = f"{ROOT}/reader"  # the released reader, whose box rules the line finder trains against
META = f"{MODELS}/meta.json"  # Indra's settings, with the 2,935 characters a reader can write
START = f"{DATA}/indra_world.pt"  # Indra's published reader as a PyTorch checkpoint (recogniser/weights.py)
NAMES = f"{ROOT}/training/names"  # given-names.csv, places.csv, people.csv
TEXT = f"{DATA}/text"  # plain text for the letter model and the drawn lines
FINDER = f"{DATA}/finder"  # the line finder's word pictures and validation pages
