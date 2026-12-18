#!/usr/bin/env bash
# Runs at every boot (also after a spot preemption): restart the sync loop and
# resume the job that was running.
BUCKET=$(curl -s -H "Metadata-Flavor: Google" \
  "http://metadata.google.internal/computeMetadata/v1/instance/attributes/bucket")
USER_HOME=$(ls -d /home/* | head -n 1)
cd "$USER_HOME/triage" 2>/dev/null || exit 0
nohup bash -c "while true; do gcloud storage rsync -r runs gs://$BUCKET/runs >/dev/null 2>&1; sleep 300; done" &
if [ -f "$USER_HOME/current_job" ]; then
  job=$(cat "$USER_HOME/current_job")
  sudo -u "$(basename "$USER_HOME")" nohup bash "gcp/jobs/$job.sh" >> "$USER_HOME/$job.log" 2>&1 &
fi
