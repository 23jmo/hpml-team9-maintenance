#!/usr/bin/env bash
# Prometheus from linkerd-viz on localhost:9090 (leave this running).
set -euo pipefail
kubectl -n linkerd-viz port-forward svc/prometheus 9090:9090
