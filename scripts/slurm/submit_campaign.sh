#!/usr/bin/env bash
# Submit the whole study as a chain of jobs; each starts only if the previous one succeeded.
#   scripts/slurm/submit_campaign.sh --dry-run        print the commands
#   SBATCH_PARTITION=gpu scripts/slurm/submit_campaign.sh
# CPU stages are part of the chain to keep it simple. Where CPU nodes exist, submit them there and drop --gres.
# The locked test is not included: review the validation results first, then run
#   python scripts/reproduce.py lock  and  sbatch scripts/slurm/job.sbatch --final test
set -euo pipefail
cd "$(dirname "$0")/../.."
dry=${1:-}
prev=""
submit() { # name, time limit, stages...
  local name=$1 limit=$2; shift 2
  local cmd=(sbatch --parsable --job-name="bfm-$name" --time="$limit" ${prev:+--dependency=afterok:$prev} scripts/slurm/job.sbatch "$@")
  if [ "$dry" = "--dry-run" ]; then echo "${cmd[*]}"; prev="<$name>"; else prev=$("${cmd[@]}"); prev=${prev%%;*}; echo "$name: job $prev"; fi
}
submit prepare     02:00:00 prepare
submit baselines   04:00:00 baselines
submit embed       02:00:00 embed
submit boost       10:00:00 boost_embeddings
submit finetune    2-00:00:00 finetune
submit simulate    08:00:00 simulate context development
submit validate    02:00:00 validate
