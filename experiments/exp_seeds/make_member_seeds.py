"""Write a teammate's own seed circuits for the seed-circuit experiment.

    python experiments/exp_seeds/make_member_seeds.py <gt-username> [--n 3] [--start 1]

Each seed is drawn at random from ~3.5 million designs (encoding gate per qubit, the pair of
trainable rotations, which qubits the 2-qubit gates join and in which direction, CNOT or CZ,
1-3 layers), with the random generator seeded by the username, so every teammate gets different
circuits and the same person always gets the same ones. Designs equal to Rishi's s1-s5 are
skipped. Only the evolvable blocks change: the protected header (data, training budget, the 10
starts, scoring) is copied byte for byte from sota/QuantumVQC/network.py.

Writes sota/QuantumVQC/seeds/<username>_<k>.py for k = start .. start+n-1.
"""
import argparse
import hashlib
import os
import random

MARK = "# --OPTION--"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SEED = os.path.join(ROOT, "sota", "QuantumVQC", "network.py")
OUT = os.path.join(ROOT, "sota", "QuantumVQC", "seeds")
N = 4  # qubits, fixed by the protected header

# Rishi's s1-s5 as (encoding per qubit, rotation pair, 2-qubit gate, edges, layers)
RING = ((0, 1), (1, 2), (2, 3), (3, 0))
TAKEN = {
    (("ry",) * N, ("ry", "rz"), "cx", RING, 2),                          # s1
    (("ry",) * N, ("ry", "rz"), "cx", RING[:3], 2),                      # s2
    (("ry",) * N, ("ry", "rz"), "cx", RING, 1),                          # s3
    (("ry",) * N, ("ry", "rz"), "cx", RING, 3),                          # s4
    (("rx",) * N, ("rz", "rx"), "cz", RING, 2),                          # s5
}


def draw(rng):
    enc = tuple(rng.choice(["ry", "rx"]) for _ in range(N))
    rot = tuple(rng.sample(["rx", "ry", "rz"], 2))
    gate = rng.choice(["cx", "cz"])
    order = rng.sample(range(N), N)                 # a chain through every qubit ...
    pairs = [(order[i], order[i + 1]) for i in range(N - 1)]
    if rng.random() < 0.5:
        pairs.append((order[-1], order[0]))         # ... closed into a ring half the time
    edges = tuple(p if rng.random() < 0.5 else p[::-1] for p in pairs)
    return enc, rot, gate, edges, rng.choice([1, 2, 3])


def blocks(enc, rot, gate, edges, layers):
    name = {"cx": "CNOT", "cz": "CZ"}[gate]
    shape = "ring" if len(edges) == N else "chain"
    feature = ("\n# -- NOTE --\n"
               "# Feature encoding: how the 4 classical Iris features become rotation angles.\n"
               "# Data is already scaled to [0, pi]. A single rotation per feature is the\n"
               "# baseline; data re-uploading (repeating this map between variational layers)\n"
               "# is a known way to raise expressivity and is deliberately NOT used here.\n"
               "# -- NOTE --\n"
               "def build_feature_map(qc, x_params):\n"
               + "".join(f"    qc.{g}(x_params[{i}], {i})\n" for i, g in enumerate(enc)) + "\n\n")
    layer = ("\n# Variational layer: the trainable rotations applied to every qubit.\n"
             "def build_variational_layer(qc, w_params, offset):\n"
             "    for i in range(N_QUBITS):\n"
             f"        qc.{rot[0]}(w_params[offset + 2 * i], i)\n"
             f"        qc.{rot[1]}(w_params[offset + 2 * i + 1], i)\n"
             "    return offset + 2 * N_QUBITS\n\n\n")
    ent = (f"\n# Entanglement topology. A {name} {shape} is the baseline; other orders, all-to-all and\n"
           "# hardware-native couplings are all reasonable alternatives.\n"
           "def build_entanglement(qc):\n"
           + "".join(f"    qc.{gate}({a}, {b})\n" for a, b in edges) + "\n\n")
    return feature, layer, ent, layers


def write(member, k, design, src):
    parts = src.split(MARK)
    feature, layer, ent, layers = blocks(*design)
    assert "N_LAYERS = 2\n" in parts[4]
    parts[1], parts[2], parts[3] = feature, layer, ent
    parts[4] = parts[4].replace("N_LAYERS = 2\n", f"N_LAYERS = {layers}\n")
    out = MARK.join(parts)
    assert out.split(MARK)[0] == src.split(MARK)[0] and out.count(MARK) == src.count(MARK)
    path = os.path.join(OUT, f"{member}_{k}.py")
    with open(path, "w") as f:
        f.write(out)
    enc, rot, gate, edges, _ = design
    gates = N + layers * (2 * N + len(edges))
    print(f"{member}_{k}: encode {'/'.join(enc)}, layers of {'+'.join(rot)}, "
          f"{gate} on {list(edges)}, {layers} layer(s), {gates} gates -> {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("member", help="your GT username, e.g. jcheng410")
    ap.add_argument("--n", type=int, default=3, help="how many seed circuits")
    ap.add_argument("--start", type=int, default=1, help="number of the first one (to add more later)")
    a = ap.parse_args()
    member = a.member.strip().lower()
    assert member.isalnum(), "use your GT username (letters and digits only)"
    rng = random.Random(int(hashlib.sha256(member.encode()).hexdigest(), 16))
    seen, designs = set(TAKEN), []
    while len(designs) < a.start + a.n - 1:   # the k-th design never depends on --n or --start
        d = draw(rng)
        if d not in seen:
            seen.add(d)
            designs.append(d)
    os.makedirs(OUT, exist_ok=True)
    src = open(SEED).read()
    for k in range(a.start, a.start + a.n):
        write(member, k, designs[k - 1], src)
