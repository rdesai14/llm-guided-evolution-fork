#!/bin/bash
# Block-split test and seed check (10 trainings, the same scoring as every circuit) for each seed
# circuit named on the command line (default s1-s5). Run on a compute node, on PACE only (scores
# differ on other machines):
#   srun -A coc -q coe-ice -p pace-cpu -N1 -n1 -c2 --mem=4G -t 40 bash experiments/exp_seeds/check_seeds.sh [seed ...]
# Writes runs/exp_seeds/seeds/<s>_metrics.json, which next_trial.sh needs before it starts a trial.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
OUT=runs/exp_seeds/seeds
mkdir -p $OUT
SEEDS=("$@")
(( ${#SEEDS[@]} )) || SEEDS=(s1 s2 s3 s4 s5)
for S in "${SEEDS[@]}"; do
    F=$([[ $S == s1 ]] && echo sota/QuantumVQC/network.py || echo sota/QuantumVQC/seeds/$S.py)
    uv run python sota/QuantumVQC/test_seed_blocks.py "$F" > /dev/null
    echo "$S ($F): $(uv run python "$F" --gene-id "$S" --out-dir $OUT | grep "obj1")"
done
