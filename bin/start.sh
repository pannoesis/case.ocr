#!/bin/bash
# start.sh: starts the app, or says that it runs. Safe to call at any time; what was being read goes on.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1; umask 077
. bin/env.sh
KEEP="${OCR_KEEP:-$PWD/keep}"; PORT="${OCR_PORT:-5070}"; mkdir -p "$KEEP"
up() { curl -s -o /dev/null -m 3 "http://127.0.0.1:$PORT/robots.txt"; }
if ! flock -n "$KEEP/running" true 2>/dev/null; then echo "The app runs already: http://127.0.0.1:$PORT"; exit 0; fi
[ "$(stat -c %s "$KEEP/log" 2>/dev/null || echo 0)" -gt 5000000 ] && mv "$KEEP/log" "$KEEP/log.old"
nice -n 15 setsid "$PY" -B server/main.py >> "$KEEP/log" 2>&1 < /dev/null &
for i in $(seq 60); do up && { echo "The app runs: http://127.0.0.1:$PORT"; echo "The reader needs about ten seconds more. To let a device in: bin/approve.sh"; exit 0; }; kill -0 $! 2>/dev/null || break; sleep .5; done
echo "The app did not start. The last lines of $KEEP/log:"; tail -5 "$KEEP/log"; exit 1
