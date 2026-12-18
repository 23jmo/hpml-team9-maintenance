#!/usr/bin/env bash
# Prometheus (linkerd-viz) on localhost:$PORT, restarted whenever it stops answering.
# A plain `kubectl port-forward` can hang without exiting (e.g. after a network blip),
# and every query then times out.
PORT=${PORT:-9091}
while true; do
  kubectl -n linkerd-viz port-forward svc/prometheus "$PORT":9090 >/dev/null 2>&1 &
  pf=$!
  sleep 5
  fails=0
  while kill -0 $pf 2>/dev/null; do
    if curl -s -m 5 -o /dev/null "localhost:$PORT/-/ready"; then fails=0; else fails=$((fails + 1)); fi
    if [ $fails -ge 2 ]; then echo "$(date) port-forward not answering; restarting"; kill $pf; break; fi
    sleep 15
  done
  wait $pf 2>/dev/null
  sleep 2
done
