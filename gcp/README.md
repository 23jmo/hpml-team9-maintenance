# GPU runs on Google Cloud (spot A100)

Spot VMs are cheap but Google can reclaim them at any time with about 30
seconds' notice. Everything here is built for that:

- every trainer saves a checkpoint every few steps and resumes with `--resume`;
- a sync loop copies run directories to a Cloud Storage bucket every 5 minutes;
- the VM is created with `--instance-termination-action=STOP`, so after a
  preemption `gcp/vm.sh start` brings it back and the startup script resumes
  the job that was running.

## Steps

```bash
gcp/vm.sh create                 # asks first; A100 40 GB (TYPE=a2-ultragpu-1g for 80 GB)
gcp/vm.sh push                   # copy the git-tracked code to the VM
gcp/vm.sh run ppo                # or grpo, bench; runs gcp/jobs/<name>.sh with resume
gcp/vm.sh logs ppo               # follow a job
gcp/vm.sh pull                   # copy run outputs back from the bucket
gcp/vm.sh stop                   # stop paying for the GPU (the disk still costs a little)
gcp/vm.sh delete                 # asks first
```

Set `ZONE` to a zone where the spot A100 quota was granted, and `BUCKET` to a
bucket name (created on first use). Check prices in the console: a spot A100
is a few dollars per hour, and the credits are about $250 in total.
