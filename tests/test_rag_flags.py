"""Granular RAG switches, the shared output line and the long-block merge.

Ported from Aadharsh's qiskit-llmge branch (tests/test_rag_flags.py) and adapted to our
seed (5 evolvable blocks; the training block is block 5 and has no helper functions)
and our mutation prompts (templates/FixedPrompts, the PROMPTS glob in constants).
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import llm_crossover
import llm_mutation
import llm_utils
from llm_utils import function_reply_instruction, merge_function_reply, output_instruction
from qiskit_rag import RAG_FLAG_ENV, REUPLOAD_NOTE, build_rag_section, rag_flags

SEED = ROOT / "sota" / "QuantumVQC" / "network.py"
BLOCKS = SEED.read_text().split("# --OPTION--")
TRAINING = len(BLOCKS) - 1
TEMPLATES = sorted((ROOT / "templates" / "FixedPrompts").glob("[cr]o*/*.txt"))
CROSSOVER = sorted((ROOT / "templates" / "CrossOver").glob("*.txt"))
MARKERS = [("retrieval", "BM25="), ("pin_api", "qiskit_imports_api.md; pinned"),
           ("pin_gate_budget", "gate_budget.md; pinned"), ("contract", "Block contract"),
           ("error_feedback", "crashed with these errors")]
ALL_REAL = dict(retrieval=True, pin_api=True, pin_gate_budget=True, contract=True,
                error_feedback=True, reupload_gating=True)


@pytest.fixture
def failure_log(tmp_path):
    path = tmp_path / "failures.jsonl"
    rows = [{"gene": f"g{i}", "gen": 1, "block": b, "op": "mutation", "error": f"TypeError: bad {i}"}
            for i, b in enumerate(range(1, len(BLOCKS)))]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return str(path)


def set_flags(monkeypatch, **on):
    for name, env in RAG_FLAG_ENV.items():
        monkeypatch.setenv(env, "1" if on.get(name) else "0")


def test_seed_has_five_evolvable_blocks():
    assert len(BLOCKS) == 6 and "def train_angles" in BLOCKS[TRAINING]
    assert TEMPLATES and CROSSOVER


@pytest.mark.parametrize("template", TEMPLATES, ids=lambda p: f"{p.parent.name}-{p.stem}")
@pytest.mark.parametrize("block", range(1, len(BLOCKS)))
def test_all_off_mutation_prompt_equals_no_rag(monkeypatch, failure_log, template, block):
    set_flags(monkeypatch)
    text = template.read_text()
    with_rag = llm_mutation.build_prompt(text, BLOCKS[block], block, True, failure_log)
    without = llm_mutation.build_prompt(text, BLOCKS[block], block, False, failure_log)
    assert with_rag[0] == without[0]
    assert with_rag[1] == [] and with_rag[2] == []


@pytest.mark.parametrize("template", CROSSOVER, ids=lambda p: p.stem)
@pytest.mark.parametrize("block", range(1, len(BLOCKS)))
def test_all_off_crossover_prompt_equals_no_rag(monkeypatch, failure_log, template, block):
    set_flags(monkeypatch)
    text = template.read_text()
    x, y = BLOCKS[block], BLOCKS[block] + "\n# variant\n"
    assert (llm_crossover.build_prompt(text, x, y, block, True, failure_log)[0]
            == llm_crossover.build_prompt(text, x, y, block, False, failure_log)[0])


def test_crossover_flag_off_keeps_crossover_prompt_plain(monkeypatch, failure_log):
    set_flags(monkeypatch, **ALL_REAL)
    text = CROSSOVER[0].read_text()
    x, y = BLOCKS[4], BLOCKS[4] + "\n# variant\n"
    assert (llm_crossover.build_prompt(text, x, y, 4, True, failure_log)[0]
            == llm_crossover.build_prompt(text, x, y, 4, False, failure_log)[0])


def test_crossover_rag_adds_notes_only_in_the_rag_arm(monkeypatch, failure_log):
    set_flags(monkeypatch, **ALL_REAL, crossover=True)
    text = CROSSOVER[0].read_text()
    x, y = BLOCKS[4], BLOCKS[4] + "\n# variant\n"
    rag, sources, *_ = llm_crossover.build_prompt(text, x, y, 4, True, failure_log)
    plain, *_ = llm_crossover.build_prompt(text, x, y, 4, False, failure_log)
    assert sources and "Retrieved Qiskit API guidance" in rag and "Qiskit API" not in plain
    assert rag.rstrip().splitlines()[-1] == plain.rstrip().splitlines()[-1]


@pytest.mark.parametrize("component, marker", MARKERS)
def test_each_component_alone(monkeypatch, failure_log, component, marker):
    set_flags(monkeypatch, **{component: True})
    text = TEMPLATES[0].read_text()
    prompt = llm_mutation.build_prompt(text, BLOCKS[4], 4, True, failure_log)[0]
    plain = llm_mutation.build_prompt(text, BLOCKS[4], 4, False, failure_log)[0]
    ending = output_instruction(False)
    assert prompt.endswith(ending) and plain.endswith(ending)
    head, base = prompt[:len(prompt) - len(ending)], plain[:len(plain) - len(ending)]
    assert marker in head and head.startswith(base) and head != base
    assert not any(m in prompt for c, m in MARKERS if c != component)


def test_reupload_note_only_for_accuracy_goals():
    flags = {name: name != "placebo" for name in RAG_FLAG_ENV}
    for block in BLOCKS[1:]:
        _, sources = build_rag_section("Make one structural mutation to this block", block, flags=flags)
        assert REUPLOAD_NOTE not in sources
    seen = [REUPLOAD_NOTE in build_rag_section("Improve this Qiskit block", b, flags=flags)[1] for b in BLOCKS[1:]]
    assert any(seen)
    ungated = dict(flags, reupload_gating=False)
    seen = [REUPLOAD_NOTE in build_rag_section("Make one structural mutation", b, flags=ungated)[1]
            for b in BLOCKS[1:]]
    assert any(seen)


def test_flags_default_on(monkeypatch):
    for env in RAG_FLAG_ENV.values():
        monkeypatch.delenv(env, raising=False)
    flags = rag_flags()
    assert all(on for name, on in flags.items() if name != "placebo")
    assert flags["placebo"] is False


@pytest.mark.parametrize("block", range(1, len(BLOCKS)))
def test_placebo_keeps_the_length_but_drops_the_qiskit_content(monkeypatch, failure_log, block):
    set_flags(monkeypatch, **ALL_REAL)
    text = TEMPLATES[0].read_text()
    real, *_ = llm_mutation.build_prompt(text, BLOCKS[block], block, True, failure_log)
    monkeypatch.setenv(RAG_FLAG_ENV["placebo"], "1")
    fake, sources, *_ = llm_mutation.build_prompt(text, BLOCKS[block], block, True, failure_log)
    plain, *_ = llm_mutation.build_prompt(text, BLOCKS[block], block, False, failure_log)
    assert sources == ["placebo"]
    assert len(fake) == len(real)
    assert fake.rstrip().splitlines()[-1] == plain.rstrip().splitlines()[-1]
    added = fake[len(plain) - len(output_instruction(False)):]
    for word in ("qiskit", "Qiskit", "qubit", "gate", "BM25", "crashed"):
        assert word not in added


def test_no_seed_block_is_long_enough_for_a_function_reply():
    assert all(function_reply_instruction(b) == "" for b in BLOCKS[1:])


def test_empty_function_reply_is_ruled_out(monkeypatch):
    monkeypatch.setattr(llm_utils, "FUNCTION_REPLY_MIN_LINES", 5)
    text = function_reply_instruction(BLOCKS[TRAINING])
    assert "This block is long. It defines train_angles." in text
    assert "an empty code block is discarded" in text


def test_function_reply_merge_keeps_unreturned_functions():
    helper = "def local_weight_search(w):\n    return w\n\n\n"
    parent = BLOCKS[TRAINING].replace("def train_angles(", helper + "def train_angles(", 1)
    reply = "def train_angles(qc, x_params, w_params, X, y, w0):\n    return None\n"
    merged = merge_function_reply(parent, reply)
    assert "def local_weight_search" in merged and merged.count("def train_angles") == 1
    assert "return None" in merged and "res = minimize" not in merged
    assert merged.count('if __name__ == "__main__":') == 1 and "MAX_ITER = 178" in merged
    full = "\n".join(l for l in parent.splitlines() if not l.startswith("MAX_ITER"))
    assert "MAX_ITER = " in merge_function_reply(parent, full)


@pytest.mark.parametrize("block", range(1, len(BLOCKS)))
def test_both_arms_end_with_the_same_output_line(monkeypatch, failure_log, block):
    set_flags(monkeypatch, **ALL_REAL)
    text = TEMPLATES[0].read_text()
    rag, *_ = llm_mutation.build_prompt(text, BLOCKS[block], block, True, failure_log)
    norag, *_ = llm_mutation.build_prompt(text, BLOCKS[block], block, False, failure_log)
    last = norag.rstrip().splitlines()[-1]
    assert last.startswith("Reply with ") and last.endswith("nothing after it.")
    assert rag.rstrip().splitlines()[-1] == last
    assert rag.count("Reply with") == norag.count("Reply with")


def test_output_line_off_restores_the_old_prompts(monkeypatch, failure_log):
    monkeypatch.setattr(llm_mutation, "OUTPUT_LINE", False)
    monkeypatch.setattr(llm_utils, "OUTPUT_LINE", False)
    set_flags(monkeypatch, retrieval=True, pin_api=True, pin_gate_budget=True, contract=True)
    text = TEMPLATES[0].read_text()
    rag, *_ = llm_mutation.build_prompt(text, BLOCKS[1], 1, True, failure_log)
    norag, *_ = llm_mutation.build_prompt(text, BLOCKS[1], 1, False, failure_log)
    assert rag.rstrip().endswith("Reply with the complete modified code block in one ```python fenced block.")
    assert "nothing after it" not in norag


def load_error_check(name="run_improved.py"):
    src = (ROOT / name).read_text()
    start = src.index("def check_contents_for_error(")
    end = src.index("\ndef ", start + 1)
    namespace = {}
    exec(src[start:end], namespace)
    return namespace["check_contents_for_error"]


@pytest.mark.parametrize("name", ["run_improved.py", "islands_wrapper.py"])
def test_a_prompt_that_mentions_tracebacks_is_not_a_failed_job(name):
    check = load_error_check(name)
    notes = (ROOT / "docs" / "rag_placebo").glob("*.md")
    prompt = "PROMPT TO LLM\n" + "\n".join(p.read_text() for p in notes) + "\nkeep the original traceback\n"
    assert check(prompt + "job done\n") is not False


@pytest.mark.parametrize("name", ["run_improved.py", "islands_wrapper.py"])
def test_a_real_python_traceback_is_a_failed_job(name):
    check = load_error_check(name)
    assert check('Traceback (most recent call last):\n  File "x.py", line 1\nValueError: bad\njob done\n') is False
