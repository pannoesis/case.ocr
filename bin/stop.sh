#!/bin/bash
# stop.sh: stops the app and its helpers. Papers stay; a page that was being read is read again at the next start.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
KEEP="${OCR_KEEP:-$PWD/keep}"
free() { flock -n "$KEEP/running" true 2>/dev/null; }
[ -e "$KEEP/running" ] && ! free || { echo "The app does not run."; exit 0; }
P=$(cat "$KEEP/running"); case "$(tr '\0' ' ' < "/proc/$P/cmdline" 2>/dev/null)" in *server/main.py*) ;; *) echo "Process $P is not the app. Nothing was stopped."; exit 1;; esac
command kill "$P"; for i in $(seq 20); do free && { echo "Stopped."; exit 0; }; sleep .25; done
command kill -9 "$P"; sleep .5; free && echo "Stopped." || { echo "It did not stop."; exit 1; }
