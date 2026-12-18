#!/usr/bin/env bash
# GKE Standard cluster for Online Boutique. CPU only.
# SPOT=1 uses spot nodes (cheaper; nodes can be reclaimed, which also makes a good
# real-world fault). Needs kubectl and the GKE auth plugin:
#   gcloud components install kubectl gke-gcloud-auth-plugin
set -euo pipefail
GCLOUD=${GCLOUD:-gcloud}
PROJECT=${PROJECT:-hpml-510801}
ZONE=${ZONE:-us-central1-a}
NAME=${NAME:-triage}
NODES=${NODES:-3}
MACHINE=${MACHINE:-e2-standard-4}
SPOT_FLAG=""
[[ "${SPOT:-0}" == "1" ]] && SPOT_FLAG="--spot"
echo "Create GKE cluster $NAME in $PROJECT/$ZONE: $NODES x $MACHINE ${SPOT_FLAG:-(on demand)}"
read -r -p "Proceed? [y/N] " ok
[[ "$ok" == "y" ]] || exit 1
$GCLOUD services enable container.googleapis.com --project "$PROJECT"
$GCLOUD container clusters create "$NAME" --project "$PROJECT" --zone "$ZONE" \
  --num-nodes "$NODES" --machine-type "$MACHINE" $SPOT_FLAG \
  --release-channel regular --enable-ip-alias --disk-type pd-standard --disk-size 50 \
  --labels purpose=hpml-triage
$GCLOUD container clusters get-credentials "$NAME" --project "$PROJECT" --zone "$ZONE"
kubectl get nodes
