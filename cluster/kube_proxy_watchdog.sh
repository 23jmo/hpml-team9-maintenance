#!/usr/bin/env bash
# `kubectl proxy` on localhost:$PORT, restarted whenever it stops answering. Recorders use
# it (KUBE_PROXY=http://localhost:$PORT) for reads, instead of one kubectl process per read.
PORT=${PORT:-8001}
while true; do
  kubectl proxy --port "$PORT" >/dev/null 2>&1 &
  pf=$!
  sleep 3
  fails=0
  while kill -0 $pf 2>/dev/null; do
    if curl -s -m 5 -o /dev/null "localhost:$PORT/version"; then fails=0; else fails=$((fails + 1)); fi
    if [ $fails -ge 2 ]; then echo "$(date) kubectl proxy not answering; restarting"; kill $pf; break; fi
    sleep 15
  done
  wait $pf 2>/dev/null
  sleep 2
done
