#!/bin/bash
# run.sh [PART...]: the tests, two parts side by side, each under a minute. Without a name: all but the real reader (./run.sh real)
cd "$(dirname "$(readlink -f "$0")")"; . ../bin/env.sh; umask 077; export PY OCR_TESTS="${OCR_TESTS:-$(mktemp -d)}"
[ $# = 0 ] && set -- settle doors papers odd odd2 crash pdf office many open fence
printf '%s\n' "$@" | xargs -P 2 -I{} bash -c 'nice -n 15 timeout 59 $PY test_{}.py > $OCR_TESTS/{}.txt 2>&1; echo $? > $OCR_TESTS/{}.code'
bad=0; for t in "$@"; do c=$(cat "$OCR_TESTS/$t.code"); echo "== $t: $([ "$c" = 0 ] && tail -2 "$OCR_TESTS/$t.txt" | grep good || { [ "$c" = 2 ] && [ "$t" = real ] && cat "$OCR_TESTS/$t.txt"; } || echo FAILED)"; [ "$c" = 0 ] || { bad=1; grep -v '^ok' "$OCR_TESTS/$t.txt"; }; done; rm -rf "$OCR_TESTS/ocr-tests"; exit $bad
