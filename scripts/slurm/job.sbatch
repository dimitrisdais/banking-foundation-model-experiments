#!/bin/bash
# Run stages of scripts/reproduce.py as a Slurm job on one GPU.
#   sbatch scripts/slurm/job.sbatch embed boost_embeddings
#   sbatch --time=2-00:00:00 scripts/slurm/job.sbatch finetune
# Adapt to your site: add --partition / --account, and --exclusive if GPU jobs must not share a node.
# Set BFM_ACTIVATE to a file that activates your Python environment (a virtual environment's bin/activate, a module script, ...).
#SBATCH --job-name=bfm
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:TERM@120
#SBATCH --output=slurm-%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?run this through sbatch}"
[ -n "${BFM_ACTIVATE:-}" ] && . "$BFM_ACTIVATE"
echo "start $(date -Is) stages: $* restarts: ${SLURM_RESTART_COUNT:-0}"

# Training saves its state on SIGTERM and exits with code 75. After that, or after a requeue by Slurm,
# finished steps are skipped and training resumes from the saved state.
python scripts/reproduce.py "$@" &
pid=$!
trap 'pkill -TERM -f egmbd.finetune -u "$USER" --parent "$pid"' TERM
while wait "$pid"; rc=$?; kill -0 "$pid" 2>/dev/null; do :; done # a signal interrupts wait; wait again until the runner has ended
if [ "$rc" -eq 75 ]; then
  echo "state saved, requeueing $(date -Is)"
  scontrol requeue "$SLURM_JOB_ID"
fi
echo "end rc=$rc $(date -Is)"
exit "$rc"
