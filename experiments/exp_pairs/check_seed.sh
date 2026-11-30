#!/bin/bash
# Block-split test and seed check (10 trainings, the same scoring as every circuit) for the seed
# circuit. Run on a compute node, on PACE only (scores differ on other machines):
#   srun -A coc -q coe-ice -p pace-cpu -N1 -n1 -c2 --mem=4G -t 40 bash experiments/exp_pairs/check_seed.sh
# It must print: obj1 val error 0.1100 (89.0% acc)   obj2 gates 28
# Writes runs/exp_pairs/seeds/s1_metrics.json, which next_trial.sh needs before it starts.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
OUT=runs/exp_pairs/seeds
mkdir -p $OUT
uv run python sota/QuantumVQC/test_seed_blocks.py sota/QuantumVQC/network.py > /dev/null
uv run python sota/QuantumVQC/network.py --gene-id s1 --out-dir $OUT | grep "obj1"
