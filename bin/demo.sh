#!/bin/bash
# demo.sh: the app with the ten sample papers, open to every browser on this computer, without any models. Ctrl+C or bin/stop.sh ends it.
cd "$(dirname "$(readlink -f "$0")")"
[ -e ../models/rec_ethiopic.onnx ] || { export OCR_READER="${TMPDIR:-/tmp}/case-ocr-demo-$UID.conf"; echo "$(readlink -f ../tests)/replay models" > "$OCR_READER"; echo "No models here: the samples open, new papers come back empty."; }
export OCR_OPEN=1; exec ./start.sh
