# Reducing gate cost without breaking a Qiskit circuit

Circuit size is one of the objectives, and smaller is better. It is the plain gate
count: every gate in the circuit costs 1, one- or two-qubit, including the 4
input-encoding RY gates (the seed has 28). Barriers and measurements cost 0. An edit
that keeps accuracy and removes gates is an improvement; an edit that adds gates must
buy accuracy.
Ways to lower the cost while keeping the circuit valid:
- Fewer layers (`N_LAYERS`) remove a full rotation + entangling block each.
- Use a linear chain instead of a ring (saves one two-qubit gate per layer).
- Entangle only the pairs that feed the readout qubits (0 and 1); gates outside their light cone
  cannot change the prediction.
- Drop rotations that add nothing: an RZ applied directly to |0> only adds a phase,
  and a diagonal gate (RZ, CZ) with only CNOTs between it and the readout cannot
  change the probabilities.
- Merge rotations: RY(a) followed by RY(b) on the same qubit equals RY(a + b).
- Use one rotation axis per qubit per layer instead of RY + RZ pairs.
If you remove gates that consumed trainable parameters, also shrink the
`ParameterVector` size in the circuit-assembly function or keep offsets consistent,
so every weight in the returned list is actually used by the circuit.
