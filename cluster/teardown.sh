#!/usr/bin/env bash
set -euo pipefail
GCLOUD=${GCLOUD:-gcloud}
PROJECT=${PROJECT:-hpml-510801}
ZONE=${ZONE:-us-central1-a}
NAME=${NAME:-triage}
read -r -p "Delete GKE cluster $NAME in $PROJECT/$ZONE? [y/N] " ok
[[ "$ok" == "y" ]] || exit 1
$GCLOUD container clusters delete "$NAME" --project "$PROJECT" --zone "$ZONE" --quiet
