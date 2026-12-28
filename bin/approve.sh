#!/bin/bash
# approve.sh             who waits, and who may open the app
# approve.sh CODE        lets the device in that shows this code
# approve.sh out NUMBER  shuts a device out (out all: every one)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1; umask 077
. bin/env.sh
exec "$PY" -B server/doors.py "$@"
