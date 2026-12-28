# Models

The trained weights are not in the repository yet: the project is at an experimental stage, and they will be released soon. Some of them derive
from Indra's, so they will come with its licence and conditions of use (`INDRA-MODEL-LICENSE.txt`); the training text also has a non-commercial
licence. Without them everything else here works: the demo, the tests, and the scoring of the results. Put these files in this folder:

| File | What it does | From |
|---|---|---|
| `orient.onnx`, `det.onnx`, `script.onnx`, `order.onnx` | turns the page, finds lines, tells scripts apart, orders lines | Indra, unchanged |
| `rec.onnx`, `rec_world.onnx`, `rec_cjk.onnx`, `rec_rtl.onnx` | read all other scripts | Indra, unchanged |
| `lm.npz`, `lm_world.npz`, `lm_cjk.npz`, `meta.json` | letter statistics and settings of those | Indra, unchanged |
| `rec_ethiopic.onnx` | reads Amharic, printed and handwritten, with the English and figures beside it | Pannoesis |
| `gate_ethiopic.onnx` | decides whether a line is ours to read | Pannoesis |
| `det_ethiopic.onnx` | finds lines on damaged, bent and photographed pages | Pannoesis |
| `lm_ethiopic.npz`, `lm_ethiopic.json` | letter statistics of Amharic | Pannoesis |
| `ethiopic.json` | name and thresholds of the Amharic reader | Pannoesis |
