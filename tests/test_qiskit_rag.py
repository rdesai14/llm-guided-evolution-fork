"""BM25 retrieval, pinned notes, block contract and failure feedback.

Ported from Aadharsh's qiskit-llmge branch and adapted to our seed: our train_angles
signature, 5 evolvable blocks, and a mutation job that splices "ERROR" instead of
raising. His run_improved.generate_template test is dropped (his QuantumVQC templates).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.qiskit_rag import (GATE_BUDGET_NOTE, PINNED_NOTE, RAG_FLAG_ENV, build_rag_section,
                            recent_failures, retrieve, retrieve_context)


def test_structural_query_retrieves_gate_topology_guidance():
    results = retrieve("change CNOT entanglement topology and add a CZ gate", top_k=2)
    assert results
    assert results[0].source in ("structural_gates.md", "two_qubit_gates.md")
    assert "cx" in results[0].text.lower()


def test_weight_query_distinguishes_parameter_binding_from_topology():
    results = retrieve("ParameterVector assign_parameters optimize rotation weights", top_k=2)
    assert results
    assert results[0].source == "parameters_and_binding.md"


def test_formatted_context_has_provenance():
    context = retrieve_context("Qiskit Statevector readout probabilities", top_k=1)
    assert "statevector_readout.md" in context
    assert "Reference:" in context


TRAINING_BLOCK = """
MAX_ITER = 178

def train_angles(qc, x_params, w_params, X, y, w0):
    def objective(w):
        return cross_entropy(qc, x_params, w_params, w, X, y)
    return minimize(objective, w0, method="COBYLA", options={"maxiter": MAX_ITER}).x
"""


def test_block_query_retrieves_block_specific_note(monkeypatch):
    for env in RAG_FLAG_ENV.values():
        monkeypatch.delenv(env, raising=False)
    text, sources = build_rag_section("Improve this block", TRAINING_BLOCK)
    assert sources[:2] == [PINNED_NOTE, GATE_BUDGET_NOTE]   # both pinned (1fb696069)
    assert "weight_training.md" in sources[2:]
    assert "def train_angles(qc, x_params, w_params, X, y, w0)" in text   # contract parsed from the block
    assert "module constant MAX_ITER" in text
    assert text.rstrip().endswith("End of the reference notes. Reply with the complete modified "
                                  "code block in one ```python fenced block.")


def test_failure_feedback_pulls_import_note_and_is_block_specific(tmp_path, monkeypatch):
    for env in RAG_FLAG_ENV.values():
        monkeypatch.delenv(env, raising=False)
    log = tmp_path / "failures.jsonl"
    rows = [
        {"block": 4, "error": "ImportError: cannot import name 'ParameterVector' from 'qiskit' (/x/qiskit/__init__.py)"},
        {"block": 2, "error": "AttributeError: 'QuantumCircuit' object has no attribute 'cnot'"},
    ]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert recent_failures(log, 4) == ["ImportError: cannot import name 'ParameterVector' from 'qiskit'"]
    text, _ = build_rag_section("Improve this block", "def build_circuit():\n    pass",
                                recent_failures(log, 4))
    assert "do not repeat them" in text and "ParameterVector" in text
    assert "qc.cnot" in text            # pinned API note is always present


def test_mutation_job_appends_rag_only_when_enabled(tmp_path, monkeypatch):
    import src.llm_mutation as mutation

    for env in RAG_FLAG_ENV.values():
        monkeypatch.delenv(env, raising=False)
    seed = ROOT / "sota" / "QuantumVQC" / "network.py"
    template = tmp_path / "t.txt"
    template.write_text("Improve this block.\n```python\n{}\n```\n")
    prompts = []
    monkeypatch.setattr(mutation, "CIRCUIT_VIEW", "off")
    monkeypatch.setattr(mutation, "generate_augmented_code",
                        lambda txt, *a, **k: prompts.append(txt) or "ERROR")
    for rag in (False, True):
        out = tmp_path / f"child_{rag}.py"
        mutation.augment_network(str(seed), str(out), str(template), qiskit_rag=rag)
        meta = json.loads(Path(f"{out}.rag.json").read_text())
        assert meta["rag"] is rag and 1 <= meta["block"] <= 5 and meta["function_reply"] is False
    assert "Retrieved Qiskit API guidance" not in prompts[0]
    assert "Retrieved Qiskit API guidance" in prompts[1]
    assert prompts[0].rstrip().splitlines()[-1] == prompts[1].rstrip().splitlines()[-1]
