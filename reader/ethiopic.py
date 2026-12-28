"""Indra OCR with the Ethiopic specialist: `load` is indra_ocr.load, and nothing in the package changes.

The specialist is three extra files in the model folder: gate_ethiopic.onnx (is this line Ethiopic?),
rec_ethiopic.onnx (reads it, in rec_world.onnx's vocabulary) and ethiopic.json (the two limits). Without any one
of them this is OrtOCR itself. The Go engine does the same in internal/indra/ethiopic.go.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from indra_ocr.document import Converter
from indra_ocr.line_mask import crop_lines
from indra_ocr.models import model_dir
from indra_ocr.pipeline import OrtOCR
from indra_ocr.rec_preproc import pad_batch, width_batches
from indra_ocr.rtl import is_rtl
from indra_ocr.vocab import Vocab

FILES = ("gate_ethiopic.onnx", "rec_ethiopic.onnx", "ethiopic.json")


def count_ethiopic(text: str) -> int:
    return sum(0x1200 <= x <= 0x139F or 0x2D80 <= x <= 0x2DDF or 0xAB00 <= x <= 0xAB2F for x in map(ord, text))


def mostly_ethiopic(text: str, share: float) -> bool:
    n = sum(not x.isspace() for x in text)
    return n > 0 and count_ethiopic(text) >= share * n


def better(read: tuple, published: tuple, share: float) -> bool:
    """Does the specialist's reading take the place of the published one? It must be Ethiopic, and the surer of the
    two, as between any two published recognizers: the gate is sometimes sure of a line in another script, and the
    published reading is then nearly always the surer one. One letter alone is no line: that is what the specialist
    makes of a speck. Where the published reading is Ethiopic itself there is no doubt about the script."""
    return mostly_ethiopic(read[0], share) and (
        mostly_ethiopic(published[0], share) or read[1] > published[1] and count_ethiopic(read[0]) > 1
    )


class Tokens(list):
    """The tokens of a specialist's reading, with the published reading it took the place of. A line that is not cut
    keeps this very list through OrtOCR.assemble."""

    published: tuple = ("", 0.0, [])


class Text(str):
    published = ""


class EthiopicOCR(OrtOCR):
    gate = None

    def __init__(self, onnx_dir, threads: int = 4, providers: list | None = None, **kw):
        super().__init__(onnx_dir, threads=threads, providers=providers, **kw)
        d = Path(onnx_dir)
        if not all((d / f).exists() for f in FILES):
            return
        import onnxruntime as ort

        limits = json.loads((d / FILES[2]).read_text())
        self.sure, self.letters = float(limits["gate"]), float(limits["letters"])
        if not (0 <= self.sure <= 1 and 0 < self.letters <= 1):
            raise ValueError(f"{FILES[2]}: gate must be from 0 to 1, and letters over 0 and up to 1")
        so = ort.SessionOptions()  # as OrtOCR's own sessions
        so.intra_op_num_threads, so.inter_op_num_threads, so.enable_cpu_mem_arena = threads, 1, False
        gate, rec = (
            ort.InferenceSession(str(d / f), so, providers=providers or ["CPUExecutionProvider"]) for f in FILES[:2]
        )
        vocab = Vocab.from_json(json.loads((d / "meta.json").read_text())["vocab_world"])
        # OrtOCR reads every line of a page with one group recognizer only for a vertical page's columns, and
        # calls that group cjk. This copy has the specialist there: its lines are cropped, batched and decoded
        # by the package's own code. No language model: lm_world was tuned on rec_world's own doubts.
        self.reader = copy.copy(self)
        self.reader.groups, self.reader.lms, self.reader.math = {"cjk": (rec, vocab)}, {}, None
        self.reader.window = 1  # it never uses the tall crops
        self.gate = gate

    def recognize(self, gray, boxes, batch: int = 64, vertical: bool = False) -> list:
        out = super().recognize(gray, boxes, batch, vertical)
        if self.gate is None or vertical or not len(boxes):  # Ethiopic is never set in columns
            return out
        crops = crop_lines(gray, boxes[:, :4], self.height, self.mask, pool=self.pool)
        sel = [j for j, p in enumerate(self.ask(crops, batch)) if p > self.sure]
        if sel:
            for j, r in zip(sel, OrtOCR.recognize(self.reader, gray, boxes[sel], batch, vertical=True)):
                if better(r, out[j], self.letters):
                    toks = Tokens(r[2])
                    toks.published, out[j] = out[j], (r[0], r[1], toks)
        return out

    def ask(self, crops: list, batch: int) -> list[float]:
        """The chance that each line is Ethiopic."""
        p = [0.0] * len(crops)
        for idx in width_batches([c.shape[1] for c in crops], batch):
            x, widths = pad_batch([crops[j] for j in idx])
            for j, v in zip(idx, self.gate.run(["p"], {"x": x, "widths": widths})[0]):
                p[j] = float(v)
        return p

    # The specialist changes what its own lines say and nothing else: the page's direction and the order model go by
    # the readings they had without it. OrtOCR.assemble takes both from the texts it is given, so they are put right here.
    _rtl, _was = False, {}
    _page_rtl = property(lambda self: self._rtl, lambda self, _: None)

    def assemble(self, wh, boxes, rec, t, vertical=False, pictures=None):
        letters = [c for r in rec for c in getattr(r[2], "published", r)[0] if c.isalpha()]
        n = sum(map(is_rtl, letters))
        self._rtl, self._was = n > len(letters) - n, {}
        return super().assemble(wh, boxes, rec, t, vertical=vertical, pictures=pictures)

    def _decode(self, toks):
        text = super()._decode(toks)
        if isinstance(toks, Tokens):
            text = Text(text)
            text.published = self._was[text.strip()] = super()._decode(toks.published[2])
        return text

    def reading_order(self, boxes, texts, wh):
        def was(x):
            mark, _, item = x.partition(" ")  # a lone list marker has joined the line: "1." + " " + text
            return (
                x.published if isinstance(x, Text) else f"{mark} {self._was[item].strip()}" if item in self._was else x
            )

        return super().reading_order(boxes, [was(x) for x in texts], wh)


def load(
    path=None,
    threads: int = 4,
    dpi: float = 200.0,
    mode: str = "auto",
    image_ocr: bool = True,
    providers: list | None = None,
    furniture: bool = False,
    math: bool = False,
) -> Converter:
    ocr = EthiopicOCR(model_dir(path, math=math), threads=threads, providers=providers, furniture=furniture, math=math)
    return Converter(ocr, dpi=dpi, mode=mode, image_ocr=image_ocr)
