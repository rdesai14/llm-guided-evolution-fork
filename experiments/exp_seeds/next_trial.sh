#!/bin/bash
# Seed-circuit experiment (Nov 2026): baseline vs everything on, one trial per arm for each of 5
# seed circuits (s1 = sota/QuantumVQC/network.py, s2-s5 = sota/QuantumVQC/seeds/<s>.py; teammates'
# own seeds <username>_<k> come from make_member_seeds.py), 35
# generations each, compared with a paired t-test (trial i of both arms starts from seed i).
# Trials are named <arm>_<seed>, e.g. baseline_s3 or all_jcheng410_2, listed one per line in
# runs/exp_seeds/queue.txt. Each seed needs its PACE seed check in runs/exp_seeds/seeds/<s>_metrics.json.
# Start the first trial by hand from the repository:  bash runs/exp_seeds/next_trial.sh
# After that the island controller runs a copy (runs/next_run.sh) when a trial finishes: this
# archives that trial to runs/exp_seeds/<trial>/, writes its run_stats JSON, starts the next trial
# and re-arms itself. log.txt records every start and finish.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"   # this clone, whoever runs it
EXP=runs/exp_seeds

seed_file() { [[ $1 == s1 ]] && echo sota/QuantumVQC/network.py || echo sota/QuantumVQC/seeds/$1.py; }

# the finished trial's jobs must be gone, apart from the controller running this script
for try in $(seq 20); do
    left=$(squeue -u "$USER" -h -o "%i %j" | grep -E "LLMGE01_Server|Island_controller|Islands_script|llm_oper|evaluateGene" | grep -v "^${SLURM_JOB_ID:-none} " || true)
    [[ -z "$left" ]] && break
    (( try == 20 )) && { echo "jobs still queued:"; echo "$left"; exit 1; }
    sleep 30
done

if [[ -f $EXP/current ]]; then
    T=$(cat $EXP/current)
    mkdir -p $EXP/$T/sota_QuantumVQC
    mv quantum_run run_job_outputs hostname.log $EXP/$T/ 2>/dev/null || true
    mv sota/QuantumVQC/models sota/QuantumVQC/renders sota/QuantumVQC/results $EXP/$T/sota_QuantumVQC/ 2>/dev/null || true
    .venv/bin/python $EXP/run_stats.py $EXP/$T/quantum_run $EXP/$T/sota_QuantumVQC/models \
        $EXP/$T/sota_QuantumVQC/results $EXP/$T/stats.json --seed $EXP/seeds/${T#*_}_metrics.json \
        || echo "run_stats failed for $T"
    echo "$T finished $(date)" >> $EXP/log.txt
    rm $EXP/current
fi
mkdir -p sota/QuantumVQC/models sota/QuantumVQC/results run_job_outputs/{evaluation,evolution,islands,server}

T=$(head -1 $EXP/queue.txt || true)
if [[ -z "$T" ]]; then
    echo "experiment finished $(date)" >> $EXP/log.txt
    exit 0
fi
S=${T#*_}
SEED=$(seed_file "$S")
[[ -f $SEED && -f $EXP/seeds/${S}_metrics.json ]] || { echo "$T: no seed $SEED or no seed check $EXP/seeds/${S}_metrics.json"; exit 1; }
sed -i 1d $EXP/queue.txt
# every switch is set either way: a trial started by the previous trial's controller inherits its environment.
# The server port is per person, so two people's servers on one GPU node don't collide.
PORT=$((8200 + $(id -u) % 700))
case $T in
    baseline_*) SW="LLMGE_CIRCUIT_VIEW=off,LLMGE_QISKIT_RAG=0,LLMGE_QD_MODE=0,LLMGE_QD_DEDUP=0" ;;
    all_*)      SW="LLMGE_CIRCUIT_VIEW=ascii,LLMGE_QISKIT_RAG=1,LLMGE_QD_MODE=1,LLMGE_QD_DEDUP=1" ;;
    *)           echo "unknown trial $T"; exit 1 ;;
esac
SW="$SW,LLMGE_SEED_NETWORK=$PWD/$SEED,LLMGE_PORT=$PORT"
echo "$T" > $EXP/current
# proof that every trial ran the same code and settings, and which seed circuit it started from
mkdir -p $EXP/$T
git rev-parse HEAD > $EXP/$T/commit.txt
cp src/cfg/constants.py $EXP/$T/constants.py
cp "$SEED" $EXP/$T/seed.py
echo 0 > runs/extra_blocks
cp $EXP/next_trial.sh runs/next_run.sh
echo "$T started $(date) with $SW" >> $EXP/log.txt
sbatch --export=ALL,$SW server.sh 5   # baseline ~6 h, all-on ~22-26 h; the 5th block is spare
