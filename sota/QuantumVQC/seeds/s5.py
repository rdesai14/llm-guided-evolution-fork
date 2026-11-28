# --PROMPT LOG--

"""
Base seed algorithm: a variational quantum classifier in Qiskit.

This is individual zero. Evolution mutates the blocks below the first
OPTION marker (see the separators further down); everything above it is fixed
scaffolding and is never handed to the LLM.

Contract with the LLM-GE harness:
  python seed_vqc.py --gene-id <id> --out-dir <dir>
writes "<obj1>, <obj2>" to <out_dir>/<gene_id>_results.csv, matching
run_improved.py check4results(). Both objectives are MINIMIZED:
  obj1 = 1 - validation accuracy, averaged over N_STARTS trainings
  obj2 = gate count
A crash, an invalid circuit, or a missing file leaves the harness to assign
INVALID_FITNESS_MAX, which is the intended failure path - do not catch broadly
and report a fake score.

Fitness is computed on VALIDATION. Every circuit is also scored on test right after
training, like ExquisiteNetV2 does, but test only goes into <gene>_metrics.json.
"""

import argparse
import ast
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector, Parameter
from qiskit.quantum_info import Statevector
# Pre-imported so mutated blocks can reach for them; the import region is not evolvable.
import math
import random
import itertools

SEED = 42
N_QUBITS = 4
N_CLASSES = 3
READOUT = [0, 1]          # ceil(log2(3)) = 2, EXAQC's readout sizing
MAX_GATE_COST = 500.0     # cost ceiling; runaway circuits are not interesting


def load_data(seed=SEED):
    """Fixed split, shared by every individual. Scaler is fit on TRAIN ONLY.

    60/20/20: test is 20% (30 flowers), validation is a quarter of the rest (30),
    training is what's left (90). Changed from test_size=0.3 on 2026-09-30, so runs
    5954305 and earlier (78/27/45) are not comparable with runs after it.
    seed is bound when the header runs (2026-11-16), so a block that sets SEED cannot move flowers.
    """
    X, y = load_iris(return_X_y=True)
    X_tr_full, X_te, y_tr_full, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tr_full, y_tr_full, test_size=0.25, random_state=seed, stratify=y_tr_full)

    scaler = MinMaxScaler(feature_range=(0.0, np.pi)).fit(X_tr)
    return (scaler.transform(X_tr), scaler.transform(X_va), scaler.transform(X_te),
            y_tr, y_va, y_te)


def gate_count(qc):
    """Objective 2. Plain gate count, the "# Gates" column EXAQC reports."""
    return float(sum(1 for inst in qc.data
                     if inst.operation.name not in ("barrier", "measure")))


# ---------------------------------------------------------------------------
# Training budget. Every individual gets the same amount of compute, and the
# count is kept HERE rather than in the training block, which stays evolvable.
# A variant may rewrite the optimizer, the initial angles, the batching, any of
# it - but every training pass runs the circuit through forward(), so the budget
# is enforced from a place the LLM cannot edit. Counting simulations rather than
# optimizer steps keeps mini-batch training honest: fewer samples per step buys
# more steps, not more compute.
TRAIN_BUDGET_EVALS = 178        # full passes over the training set, measured in §5
_PASSES = 0                     # forward() calls made while training
_PASS_LIMIT = None              # set in main() once the training set size is known
_COUNTING = False               # only training counts, scoring afterwards does not
_BEST = [float("inf"), None]    # best (training loss, weights) seen while training
_FIRST = [None]                 # the angles each training actually started from
N_STARTS = 10                  # trainings per individual from different starting angles; obj1 averages them


class BudgetSpent(Exception):
    """Raised inside forward() when an individual has used its training budget."""


# Readout (locked 2026-11-09): marginal over READOUT qubits -> class probabilities.
# EXAQC's scheme throws away the |11> mass and renormalizes the rest. This was an evolvable
# block until Llama started "improving" circuits by rewriting it (a softmax, N_CLASSES = 10)
# instead of changing the circuit, so it lives here now and forward() binds this copy:
# a block that redefines readout_probabilities, N_CLASSES or READOUT changes nothing.
def readout_probabilities(probs, n_classes=N_CLASSES):
    p = np.asarray(probs[:n_classes], dtype=float)
    total = p.sum()
    if total <= 0:
        return np.full(n_classes, 1.0 / n_classes)
    return p / total


def forward(qc, x_params, w_params, x_vals, w_vals, _readout=readout_probabilities, _qubits=tuple(READOUT)):
    """Bind one sample plus the weights and return class probabilities."""
    global _PASSES
    if _COUNTING:
        _PASSES += 1
        if _PASSES == 1:
            _FIRST[0] = tuple(float(v) for v in w_vals)
        if _PASS_LIMIT is not None and _PASSES > _PASS_LIMIT:
            raise BudgetSpent(f"training budget of {TRAIN_BUDGET_EVALS} passes is spent")
    bound = qc.assign_parameters(
        {**dict(zip(x_params, x_vals)), **dict(zip(w_params, w_vals))})
    probs = Statevector(bound).probabilities(list(_qubits))
    return _readout(probs)


def cross_entropy(qc, xp, wp, w_vals, X, y):
    eps = 1e-10
    total = 0.0
    for xi, yi in zip(X, y):
        p = forward(qc, xp, wp, xi, w_vals)
        total -= np.log(p[yi] + eps)
    loss = total / len(X)
    # Remember the best angles seen while training, so an individual that runs out
    # of budget mid-search still gets scored on its best work rather than dying.
    if _COUNTING and loss < _BEST[0]:
        _BEST[0], _BEST[1] = loss, np.array(w_vals, dtype=float)
    return loss


def accuracy(qc, xp, wp, w_vals, X, y):
    correct = sum(int(np.argmax(forward(qc, xp, wp, xi, w_vals)) == yi)
                  for xi, yi in zip(X, y))
    return correct / len(X)


def soft_accuracy(qc, xp, wp, w_vals, X, y):
    """Average probability on the true class, after the readout drops |11> and rescales.

    accuracy() gives a flower full credit when its true class is the most likely one;
    this gives it the probability itself, so 0.42 vs 0.40 earns 0.42, not 1. Recorded
    in the metrics only (2026-10-08); selection still uses accuracy().
    """
    return float(np.mean([forward(qc, xp, wp, xi, w_vals)[yi] for xi, yi in zip(X, y)]))


def write_results(out_dir, gene_id, obj1, obj2, extra=None):
    """run_improved.py reads the first two values; anything after is diagnostic."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{gene_id}_results.csv")
    with open(path, "w") as f:
        f.write(f"{obj1}, {obj2}" + ("" if extra is None else f", {extra}"))
    return path


def fingerprint(qc, xp, wp, X):
    """What this individual does, as a hash, for QD_DEDUP (Deshna's quantum-seeds-qd branch).

    Class probabilities on 24 training flowers at two fixed random angle sets, the gate
    count (obj2), and the training block's code without comments. Two circuits with the
    same hash get the same score, so a repeat does not need training again.
    """
    h = hashlib.md5()
    for s in (7, 11):
        w = np.random.default_rng(s).uniform(0, 2 * np.pi, len(wp))
        h.update(np.round([forward(qc, xp, wp, xi, w) for xi in X[:24]], 4).tobytes())
    h.update(str(gate_count(qc)).encode())
    training_block = open(__file__).read().split("# --" "OPTION--")[-1]  # written in two halves: the whole marker here would split the file
    try:
        h.update(ast.dump(ast.parse(training_block)).encode())
    except SyntaxError:
        h.update(training_block.encode())
    return h.hexdigest()


def main(n_starts=N_STARTS, fingerprint=fingerprint, seed=SEED):
    # n_starts and seed are bound here, when the protected header runs, so a block that
    # rebinds N_STARTS or SEED cannot change how many times or from where it is trained.
    ap = argparse.ArgumentParser()
    ap.add_argument("--gene-id", default="seed")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    t0 = time.perf_counter()
    X_tr, X_va, _, y_tr, y_va, _ = load_data()

    qc, xp, wp = build_circuit()
    if len(wp) == 0:
        raise ValueError("circuit has no trainable parameters")

    # QD_DEDUP: run_improved.py lists the fingerprints of every circuit already scored this
    # run. One that behaves the same is not trained again and gets the worst score.
    seen_path = os.environ.get("LLMGE_SEEN_FINGERPRINTS")
    fp = fingerprint(qc, xp, wp, X_tr) if seen_path else None
    if fp is not None and os.path.exists(seen_path) and fp in open(seen_path).read().split():
        write_results(args.out_dir, args.gene_id, float("inf"), float("inf"))
        with open(os.path.join(args.out_dir, f"{args.gene_id}_metrics.json"), "w") as f:
            json.dump({"gene_id": args.gene_id, "duplicate": True, "fingerprint": fp,
                       "gates": gate_count(qc)}, f, indent=1, sort_keys=True)
        print(f"gene {args.gene_id}: behaves like a circuit already scored this run, not trained")
        return

    # Multi-start (2026-10-03). One training run is a lottery: the seed alone scored
    # 76.7-93.3% validation over 20 starting points, so a single-start "win" over it
    # meant nothing. Every circuit is now trained N_STARTS times from different
    # starting angles (SEED, SEED+1, ...), each with the full training budget, and
    # every score below is the average over the starts.
    # The starting angles are drawn here and handed to train_angles (2026-11-16). They
    # used to be drawn inside the training block from SEED, which Llama could not see
    # defined, so ~1 in 15 rewrites pinned it (SEED = 42) and the 10 trainings became one.
    global _COUNTING, _PASS_LIMIT, _PASSES
    _PASS_LIMIT = TRAIN_BUDGET_EVALS * len(X_tr)
    starts, firsts = [], []
    for k in range(n_starts):
        w0 = np.random.default_rng(seed + k).uniform(0, 2 * np.pi, len(wp))
        _PASSES = 0
        _BEST[0], _BEST[1] = float("inf"), None
        _FIRST[0] = None
        _COUNTING = True
        try:
            w = train_angles(qc, xp, wp, X_tr, y_tr, w0.copy())
        except BudgetSpent:
            if _BEST[1] is None:
                raise                      # trained without using cross_entropy: no angles to keep
            w = _BEST[1]
        finally:
            _COUNTING = False
        firsts.append(_FIRST[0])
        # No test scores here (2026-11-14): a run never sees the 30 test flowers. final_eval.py
        # retrains the circuits a run selected and scores them on test once, afterwards.
        starts.append({
            "seed": seed + k, "train_passes": _PASSES,
            "val_accuracy": accuracy(qc, xp, wp, w, X_va, y_va),
            "val_cross_entropy": cross_entropy(qc, xp, wp, w, X_va, y_va),
            "val_soft_accuracy": soft_accuracy(qc, xp, wp, w, X_va, y_va),
            "train_accuracy": accuracy(qc, xp, wp, w, X_tr, y_tr),
            "train_cross_entropy": cross_entropy(qc, xp, wp, w, X_tr, y_tr),
        })
    # A training block that ignores w0 and starts from its own fixed angles turns 10 trainings
    # into one repeated 10 times. Compare where each training really started, not where it
    # ended: on PACE identical starts end ~1e-8 apart, which slipped past an exact-loss check.
    if n_starts > 1 and firsts[0] is not None and len(set(firsts)) == 1:
        raise ValueError(f"all {n_starts} trainings started from the same angles: "
                         "train_angles must start from the w0 it is given")
    avg = {key: float(np.mean([s[key] for s in starts])) for key in starts[0] if key != "seed"}

    # Both objectives MINIMIZE and both are what EXAQC's Table 1 reports: accuracy
    # (as its error, so lower is better) and a plain gate count. Accuracy is the
    # average VALIDATION accuracy over the starts; the cross-entropy rides along as
    # a third value.
    val_acc, val_ce = avg["val_accuracy"], avg["val_cross_entropy"]
    obj1 = 1.0 - val_acc
    obj2 = min(gate_count(qc), MAX_GATE_COST)

    if not np.isfinite(val_ce):
        raise ValueError(f"non-finite validation loss: {val_ce}")

    path = write_results(args.out_dir, args.gene_id, obj1, obj2, extra=val_ce)
    print(f"gene {args.gene_id}")
    print(f"  qubits {qc.num_qubits}  depth {qc.depth()}  params {len(wp)}")
    print(f"  obj1 val error {obj1:.4f} ({val_acc:.1%} acc)   obj2 gates {obj2:.0f}"
          f"   [val cross-entropy {val_ce:.4f}]")
    print(f"  averaged over {n_starts} starts:   train acc {avg['train_accuracy']:.1%}"
          f"   val acc {val_acc:.1%}"
          f"   val soft acc {avg['val_soft_accuracy']:.1%}")
    print("  val acc per start: " + " ".join(f"{s['val_accuracy']:.1%}" for s in starts))

    # Every metric we might want to plot, so a Pareto front can be redrawn on any
    # pair afterwards without re-running anything. The harness never reads this
    # file; obj1 and obj2 in the results file are what selection uses.
    two_qubit = sum(1 for inst in qc.data
                    if inst.operation.num_qubits >= 2
                    and inst.operation.name not in ("barrier", "measure"))
    metrics = {
        "gene_id": args.gene_id,
        "obj1_val_error": obj1, "obj2_gates": obj2,
        "val_accuracy": val_acc, "val_cross_entropy": val_ce,
        "val_soft_accuracy": avg["val_soft_accuracy"],
        "train_accuracy": avg["train_accuracy"], "train_cross_entropy": avg["train_cross_entropy"],
        "val_accuracy_sd": float(np.std([s["val_accuracy"] for s in starts])),
        "gates": gate_count(qc),
        "two_qubit_gates": two_qubit, "depth": qc.depth(),
        "n_qubits": qc.num_qubits, "n_params": len(wp),
        "n_starts": n_starts, "starts": starts,
        "train_passes": max(s["train_passes"] for s in starts),      # per start, the most any used
        "train_evals": max(s["train_passes"] for s in starts) / max(len(X_tr), 1),
        "budget_evals": TRAIN_BUDGET_EVALS,
        "budget_spent": any(s["train_passes"] >= _PASS_LIMIT for s in starts),
        "seconds": time.perf_counter() - t0,
    }
    if fp is not None:
        metrics["fingerprint"] = fp
    mpath = os.path.join(args.out_dir, f"{args.gene_id}_metrics.json")
    with open(mpath, "w") as f:
        json.dump(metrics, f, indent=1, sort_keys=True)
    print(f"  metrics -> {mpath}   (used {metrics['train_evals']:.0f} of "
          f"{TRAIN_BUDGET_EVALS} training evals per start)")

    print(f"  wrote {path}   ({time.perf_counter() - t0:.1f}s)")


# --OPTION--
# -- NOTE --
# Feature encoding: how the 4 classical Iris features become rotation angles.
# Data is already scaled to [0, pi]. A single RX rotation per feature is the
# baseline; data re-uploading (repeating this map between variational layers)
# is a known way to raise expressivity and is deliberately NOT used here.
# -- NOTE --
def build_feature_map(qc, x_params):
    for i in range(N_QUBITS):
        qc.rx(x_params[i], i)


# --OPTION--
# Variational layer: the trainable rotations applied to every qubit.
def build_variational_layer(qc, w_params, offset):
    for i in range(N_QUBITS):
        qc.rz(w_params[offset + 2 * i], i)
        qc.rx(w_params[offset + 2 * i + 1], i)
    return offset + 2 * N_QUBITS


# --OPTION--
# Entanglement topology. A CZ ring is the baseline; CNOT, linear, all-to-all and
# hardware-native couplings are all reasonable alternatives.
def build_entanglement(qc):
    for i in range(N_QUBITS):
        qc.cz(i, (i + 1) % N_QUBITS)


# --OPTION--
# Circuit assembly. Depth lives here.
N_LAYERS = 2

def build_circuit():
    n_weights = N_LAYERS * 2 * N_QUBITS
    x_params = ParameterVector("x", N_QUBITS)
    w_params = ParameterVector("w", n_weights)

    qc = QuantumCircuit(N_QUBITS)
    build_feature_map(qc, x_params)
    offset = 0
    for _ in range(N_LAYERS):
        offset = build_variational_layer(qc, w_params, offset)
        build_entanglement(qc)
    return qc, list(x_params), list(w_params)


# --OPTION--
# Training the angles. COBYLA is gradient-free and cheap; Adam via
# qiskit-machine-learning + TorchConnector is the EXAQC-faithful alternative.
# main() calls train_angles 10 times, each with different starting angles w0, and
# averages the scores, so start from the w0 given rather than drawing your own.
MAX_ITER = 178   # 178 is where the loss is within 1% of its final value

def train_angles(qc, x_params, w_params, X, y, w0):
    def objective(w):
        return cross_entropy(qc, x_params, w_params, w, X, y)

    res = minimize(objective, w0, method="COBYLA",
                   options={"maxiter": MAX_ITER, "disp": False})
    return res.x


# -- NOTE --
# Entry point. Mutating this block breaks the results contract and the
# individual will score INVALID_FITNESS_MAX.
# -- NOTE --
if __name__ == "__main__":
    main()
