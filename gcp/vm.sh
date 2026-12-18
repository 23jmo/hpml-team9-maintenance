#!/usr/bin/env bash
# Spot A100 VM for training and benchmarks. See gcp/README.md.
set -euo pipefail
GCLOUD=${GCLOUD:-gcloud}
PROJECT=${PROJECT:-hpml-510801}
ZONE=${ZONE:-us-central1-a}
NAME=${NAME:-triage-a100}
TYPE=${TYPE:-a2-highgpu-1g}          # A100 40 GB; a2-ultragpu-1g is A100 80 GB
BUCKET=${BUCKET:-${PROJECT}-triage-runs}
DISK=${DISK:-200}
here=$(cd "$(dirname "$0")/.." && pwd)
ssh() { $GCLOUD compute ssh "$NAME" --project "$PROJECT" --zone "$ZONE" --command "$1"; }

case "${1:-}" in
create)
  FAMILY=${FAMILY:-$($GCLOUD compute images list --project deeplearning-platform-release \
      --no-standard-images --filter="family~'pytorch' AND family~'cu12' AND family~'ubuntu'" \
      --sort-by=~creationTimestamp --limit=1 --format='value(family)')}
  echo "Create spot VM $NAME ($TYPE, image family $FAMILY, ${DISK} GB) in $PROJECT/$ZONE"
  read -r -p "This bills the GPU by the hour while running. Proceed? [y/N] " ok
  [[ "$ok" == "y" ]] || exit 1
  $GCLOUD storage buckets describe "gs://$BUCKET" --project "$PROJECT" >/dev/null 2>&1 || \
    $GCLOUD storage buckets create "gs://$BUCKET" --project "$PROJECT" --location "${ZONE%-*}"
  $GCLOUD compute instances create "$NAME" --project "$PROJECT" --zone "$ZONE" \
    --machine-type "$TYPE" --provisioning-model=SPOT --instance-termination-action=STOP \
    --maintenance-policy=TERMINATE --image-project deeplearning-platform-release \
    --image-family "$FAMILY" --boot-disk-size "${DISK}GB" --boot-disk-type pd-ssd \
    --scopes cloud-platform --metadata "install-nvidia-driver=True,bucket=$BUCKET" \
    --metadata-from-file "startup-script=$here/gcp/startup.sh" --labels purpose=hpml-triage
  ;;
push)
  tmp=$(mktemp -d)
  (cd "$here" && git ls-files -z -co --exclude-standard | xargs -0 tar -czf "$tmp/code.tgz")
  $GCLOUD compute scp "$tmp/code.tgz" "$NAME:~/code.tgz" --project "$PROJECT" --zone "$ZONE"
  # Python 3.12 environment (the image's 3.10 is too old for current transformers/peft);
  # vLLM brings a CUDA build of PyTorch that matches it.
  ssh "mkdir -p ~/triage && tar -xzf ~/code.tgz -C ~/triage 2>/dev/null; cd ~/triage && \
       ( [ -x ~/venv/bin/python ] || ( python3 -m pip install -q --user uv && \
         ~/.local/bin/uv venv -q -p 3.12 ~/venv && \
         ~/.local/bin/uv pip install -q -p ~/venv/bin/python vllm ) ) && \
       ~/.local/bin/uv pip install -q -p ~/venv/bin/python -r requirements-llm.txt numpy"
  ;;
run)
  job=${2:?job name: ppo, grpo or bench}
  ssh "cd ~/triage && echo $job > ~/current_job && nohup bash gcp/jobs/$job.sh > ~/$job.log 2>&1 &"
  ;;
logs) ssh "tail -n 50 -f ~/${2:-ppo}.log" ;;
pull)
  mkdir -p "$here/runs"
  $GCLOUD storage rsync -r "gs://$BUCKET/runs" "$here/runs"
  ;;
start) $GCLOUD compute instances start "$NAME" --project "$PROJECT" --zone "$ZONE" ;;
stop)  $GCLOUD compute instances stop "$NAME" --project "$PROJECT" --zone "$ZONE" ;;
delete)
  read -r -p "Delete VM $NAME and its disk? Runs already synced to gs://$BUCKET stay. [y/N] " ok
  [[ "$ok" == "y" ]] || exit 1
  $GCLOUD compute instances delete "$NAME" --project "$PROJECT" --zone "$ZONE" --quiet
  ;;
*) echo "usage: $0 create|push|run <job>|logs <job>|pull|start|stop|delete"; exit 1 ;;
esac
