#!/usr/bin/env bash
#SBATCH --job-name=guide-study
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100000M
#SBATCH --time=22:00:00
#SBATCH --output=slurm-%j.out

# Submit from the repository root. Select your local account and CPU partition at submission.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PATH="$HOME/.pixi/bin:$PATH"
export OGFG_CORES="${SLURM_CPUS_PER_TASK:?}"
export OGFG_CONVERT_WORKERS=2
: "${OGFG_WORK:?Set OGFG_WORK to a dedicated writable directory before submitting}"
: "${OGFG_RAW:?Set OGFG_RAW to the folder containing the 41 verified inputs}"
pixi run --locked raw
pixi run --locked compare
