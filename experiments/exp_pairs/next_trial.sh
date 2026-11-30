#!/bin/bash
# Paired experiment (Dec 2026, Aadharsh's setup): baseline vs everything on, from one seed circuit
# (sota/QuantumVQC/network.py), 35 generations each, compared with a paired t-test. Each seed
# number gets one generation 0, built and scored once with everything off (init_<seed>), and both
# arms of that seed start from a copy of it with the same LLMGE_RANDOM_SEED, so the arms differ
# only in the four switches.
# Trials are <arm>_<seed>, one per line in runs/exp_pairs/queue.txt: baseline_3 and all_3, or
# baseline_<user>_<k> for teammates, whose seed number comes from their username so nobody repeats
# anyone else's. Arms: baseline (everything off), rag, ascii, qd (MAP-Elites + dedup) or all; each
# is compared with the baseline of the same seed. A seed's init runs by itself before its first
# arm; it is not queued.
# Needs the PACE seed check in runs/exp_pairs/seeds/s1_metrics.json (check_seed.sh).
# Start the first run by hand from the repository:  bash runs/exp_pairs/next_trial.sh
# After that the island controller runs a copy (runs/next_run.sh) when a run finishes: this archives
# it to runs/exp_pairs/<run>/, writes an arm's run_stats JSON, starts the next run and re-arms
# itself. log.txt records every start and finish.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"   # this clone, whoever runs it
EXP=runs/exp_pairs
SOTA=sota/QuantumVQC
OFF="LLMGE_CIRCUIT_VIEW=off,LLMGE_QISKIT_RAG=0,LLMGE_QD_MODE=0,LLMGE_QD_DEDUP=0"
ARMS="baseline|rag|ascii|qd|all"
switches() {
    case $1 in
        baseline) echo "$OFF" ;;
        rag)      echo "LLMGE_CIRCUIT_VIEW=off,LLMGE_QISKIT_RAG=1,LLMGE_QD_MODE=0,LLMGE_QD_DEDUP=0" ;;
        ascii)    echo "LLMGE_CIRCUIT_VIEW=ascii,LLMGE_QISKIT_RAG=0,LLMGE_QD_MODE=0,LLMGE_QD_DEDUP=0" ;;
        qd)       echo "LLMGE_CIRCUIT_VIEW=off,LLMGE_QISKIT_RAG=0,LLMGE_QD_MODE=1,LLMGE_QD_DEDUP=1" ;;
        all)      echo "LLMGE_CIRCUIT_VIEW=ascii,LLMGE_QISKIT_RAG=1,LLMGE_QD_MODE=1,LLMGE_QD_DEDUP=1" ;;
    esac
}

# a mistyped arm would only fail once the runs before it finished, so check the whole queue now
bad=$(grep -vxE "($ARMS)_[A-Za-z0-9]+(_[0-9]+)?" $EXP/queue.txt || true)
[[ -n "$bad" ]] && { echo "unknown runs in $EXP/queue.txt (arms are ${ARMS//|/, }):"; echo "$bad"; exit 1; }

# a seed is a number, or <user>_<k>: k plus ten times a number taken from the username
seed_number() { [[ $1 =~ ^[0-9]+$ ]] && echo "$1" || echo $(( $(printf %s "${1%_*}" | cksum | cut -d' ' -f1) % 100000 * 10 + ${1##*_} )); }

# the finished run's jobs must be gone, apart from the controller running this script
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
    mv $SOTA/models $SOTA/renders $SOTA/results $EXP/$T/sota_QuantumVQC/ 2>/dev/null || true
    if [[ $T != init_* ]]; then
        .venv/bin/python $EXP/run_stats.py $EXP/$T/quantum_run $EXP/$T/sota_QuantumVQC/models \
            $EXP/$T/sota_QuantumVQC/results $EXP/$T/stats.json --seed $EXP/seeds/s1_metrics.json \
            || echo "run_stats failed for $T"
    fi
    echo "$T finished $(date)" >> $EXP/log.txt
    rm $EXP/current
fi
[[ -e quantum_run ]] && { echo "quantum_run already exists; archive it first"; exit 1; }
[[ -f $EXP/seeds/s1_metrics.json ]] || { echo "no seed check $EXP/seeds/s1_metrics.json"; exit 1; }
mkdir -p $SOTA/models $SOTA/results run_job_outputs/{evaluation,evolution,islands,server}

T=$(head -1 $EXP/queue.txt || true)
if [[ -z "$T" ]]; then
    echo "experiment finished $(date)" >> $EXP/log.txt
    exit 0
fi
S=${T#*_}
INIT=$EXP/init_$S
SW=$(switches "${T%%_*}")
if [[ -f $INIT/quantum_run/global_data/global_gen_0.pkl ]]; then
    sed -i 1d $EXP/queue.txt
    # start from a copy of this seed's generation 0; the run resumes from its checkpoint
    cp -r $INIT/quantum_run .
    cp -r $INIT/sota_QuantumVQC/models/. $SOTA/models/
    cp -r $INIT/sota_QuantumVQC/results/. $SOTA/results/
    SW="$SW,LLMGE_INIT_ONLY=0"
else
    # build and score this seed's generation 0 first, everything off; the arm stays queued
    T=init_$S
    SW="$OFF,LLMGE_INIT_ONLY=1"
fi
# every switch is set either way: a run started by the previous run's controller inherits its environment.
# The server port is per person, so two people's servers on one GPU node don't collide.
SW="$SW,LLMGE_RANDOM_SEED=$(seed_number "$S"),LLMGE_SEED_NETWORK=$PWD/$SOTA/network.py,LLMGE_PORT=$((8200 + $(id -u) % 700))"
echo "$T" > $EXP/current
# proof that every run used the same code and settings; a leftover folder from a failed attempt is kept aside
[[ -d $EXP/$T ]] && mv $EXP/$T $EXP/${T}_failed_$(date +%s)
mkdir -p $EXP/$T
git rev-parse HEAD > $EXP/$T/commit.txt
cp src/cfg/constants.py $EXP/$T/constants.py
echo 0 > runs/extra_blocks
cp $EXP/next_trial.sh runs/next_run.sh
echo "$T started $(date) with $SW" >> $EXP/log.txt
sbatch --export=ALL,$SW server.sh 5   # init ~1-2 h, baseline ~6-12 h, all-on ~22-26 h; spare blocks unused
