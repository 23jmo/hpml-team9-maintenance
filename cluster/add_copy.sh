#!/usr/bin/env bash
# Another isolated copy of Online Boutique on its own node pool, so several
# recordings or evaluations can run at once without sharing CPUs.
#
#   cluster/add_copy.sh boutique3 eval3        # namespace, node pool (created if missing)
#   gcloud container node-pools delete eval3 --cluster triage --zone us-central1-a   # when done
#
# The copy matches cluster/install.sh's: the same release, the Linkerd proxy in
# every pod, the load generator at 40 users, and no external load balancer.
# Linkerd, its Prometheus and Chaos Mesh are shared with the first copy.
set -euo pipefail
NS=$1
POOL=$2
CLUSTER=${CLUSTER:-triage}
ZONE=${ZONE:-us-central1-a}
NODES=${NODES:-3}
OB_VERSION=${OB_VERSION:-v0.10.7}

if ! gcloud container node-pools describe "$POOL" --cluster "$CLUSTER" --zone "$ZONE" >/dev/null 2>&1; then
  # pd-standard: GKE's default pd-balanced counts against the regional SSD quota.
  gcloud container node-pools create "$POOL" --cluster "$CLUSTER" --zone "$ZONE" \
    --machine-type e2-standard-4 --num-nodes "$NODES" --disk-size 50 --disk-type pd-standard \
    --node-labels=pool="$POOL"
fi
kubectl create namespace "$NS" --dry-run=client -o yaml | kubectl apply -f -
kubectl annotate namespace "$NS" linkerd.io/inject=enabled --overwrite
kubectl -n "$NS" apply -f "https://raw.githubusercontent.com/GoogleCloudPlatform/microservices-demo/${OB_VERSION}/release/kubernetes-manifests.yaml"
kubectl -n "$NS" delete svc frontend-external --ignore-not-found
kubectl -n "$NS" set env deploy/loadgenerator USERS=40 RATE=1
for d in $(kubectl -n "$NS" get deploy -o name); do
  kubectl -n "$NS" patch "$d" --type merge -p "{\"spec\":{\"template\":{\"spec\":{\"nodeSelector\":{\"pool\":\"$POOL\"}}}}}" >/dev/null
done
kubectl -n "$NS" rollout status deployment/frontend --timeout=10m
kubectl -n "$NS" wait --for=condition=Available deployment --all --timeout=10m
echo "Copy $NS is up on node pool $POOL."
