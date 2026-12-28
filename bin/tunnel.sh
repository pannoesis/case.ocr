#!/bin/bash
# tunnel.sh open | close: your address -> this app and nothing else. Closing it takes the app off the internet at once.
umask 077; C="${CASEOCR_TUNNEL:-$HOME/.cloudflared/case-ocr.yml}"; K="$(dirname "$(readlink -f "$0")")/../keep"; P=$(pgrep -f "cloudflared --config $C tunnel run" | head -1)
case $1 in
  open) [ -n "$P" ] && { echo "Open already."; exit; }; setsid nohup cloudflared --config $C tunnel run >> $K/tunnel.log 2>&1 < /dev/null & sleep 6; pgrep -f "cloudflared --config $C tunnel run" > /dev/null && echo "Open: your address" || { echo "It did not open:"; tail -3 $K/tunnel.log; } ;;
  close) [ -n "$P" ] && command kill $P && { for i in $(seq 40); do command kill -0 $P 2>/dev/null || break; sleep .5; done; echo "Closed."; } || echo "It was not open." ;;
  *) echo "tunnel.sh open | close" ;;
esac
