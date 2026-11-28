import os
import sys
import re
import time
import glob
import numpy as np
import transformers
import argparse
from pathlib import Path

# Ensure repo root is on sys.path so `src` imports work even when launched from nested dirs
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from cfg.constants import *
from utils.print_utils import box_print

from llm_utils import (split_file, submit_mixtral, submit_mixtral_hf, 
                       llm_code_qc, str2bool, generate_augmented_code, 
                       extract_note, clean_code_from_llm, retrieve_base_code,
                       function_reply_instruction, merge_function_reply, output_instruction)
from vlm_utils import CIRCUIT_VIEW, circuit_note
from qiskit_rag import build_rag_section, recent_failures, rag_flags
import json

def validate_generated_chunk(code_from_llm):
    """Reject common invalid patterns as defined by config"""
    try:
        for pattern, reason in FORBIDDEN_PATTERNS:
            if pattern in code_from_llm:
                return False, reason
        return True, ""
    except NameError:
        #if FORBIDDEN_PATTERNS not defined return true
        return True, ""

def build_prompt(template_txt, code2llm, block, qiskit_rag, failure_log):
    """Mutation prompt for one block. Both arms get the long-block instruction and the
    closing output line; only the RAG arm (qiskit_rag) gets notes, contract and errors."""
    txt2llm = template_txt.replace("{}", code2llm.strip(), 1)
    long_block = function_reply_instruction(code2llm)
    txt2llm += long_block
    rag_sources, failures = [], []
    if qiskit_rag:
        # Per-mutation retrieval: the query is this block's code + the mutation goal +
        # the errors recent children of this block died with (see src/qiskit_rag.py).
        flags = rag_flags()
        goal = template_txt.split("```")[0]
        failures = recent_failures(failure_log, block) if flags["error_feedback"] else []
        reply = None if OUTPUT_LINE else ("the changed functions" if long_block else "the complete modified code block")
        rag_txt, rag_sources = build_rag_section(goal, code2llm, failures, flags=flags, reply=reply)
        txt2llm += rag_txt
    txt2llm += output_instruction(bool(long_block))
    return txt2llm, rag_sources, failures, bool(long_block)


def augment_network(input_filename='network.py', output_filename='network_x.py', template_txt=None,
                    top_p=0.15, llm_model=LLM_DEEPSEEK, temperature=0.1, apply_quality_control=False,
                    qiskit_rag=False, failure_log=None):
    
    print(f'Loading {input_filename} code')
    print('Using')
    parts = split_file(input_filename)
    augment_idx = np.random.randint(1, len(parts))
    # select code to be augmented randomly 
    code2llm = parts[augment_idx]
    # prompt_templates = glob.glob(f'{ROOT_DIR}/templates/FixedPrompts/*/*.txt')
    # template_path = np.random.choice(prompt_templates)
    # template_path = f'{ROOT_DIR}/templates/{fname}'

    fname = os.path.join(ROOT_DIR, template_txt)
    with open(fname, 'r') as file:
        template_txt = file.read()
    
    # Prompt templates use a single literal "{}" marker for the code chunk.
    # Using str.format would treat JSON/dict examples in the prompt as fields.
    if "{}" not in template_txt:
        raise ValueError(f"Prompt template {fname} must contain a literal {{}} code placeholder")
    txt2llm, rag_sources, failures, long_block = build_prompt(template_txt, code2llm, augment_idx,
                                                              qiskit_rag, failure_log)
    if CIRCUIT_VIEW != "off":  # H2: show the parent's whole circuit (ascii drawing or Gemma's notes)
        txt2llm = circuit_note(input_filename, os.path.join(SOTA_ROOT, "renders")) + txt2llm
    print(f"Run flags: rag={bool(qiskit_rag)} {rag_flags() if qiskit_rag else {}} "
          f"output_tokens={LLM_OUTPUT_TOKENS} function_reply={long_block} "
          f"circuit_view={CIRCUIT_VIEW} output_line={OUTPUT_LINE}", flush=True)
    if qiskit_rag:
        print(f"RAG block {augment_idx}: sources {', '.join(rag_sources)}; "
              f"{len(failures)} recent error(s) fed back", flush=True)
    Path(f"{output_filename}.rag.json").write_text(json.dumps(
        {"op": "mutation", "block": augment_idx, "rag": bool(qiskit_rag), "sources": rag_sources,
         "function_reply": long_block}))
    code_from_llm = generate_augmented_code(txt2llm, augment_idx-1, apply_quality_control,
                                            top_p, llm_model, temperature)
    
    if not code_from_llm:
        code_from_llm = txt2llm
    else:
        valid_code, invalid_reason = validate_generated_chunk(code_from_llm)
        if not valid_code:
            print(f"Rejected generated chunk: {invalid_reason}. Falling back to parent chunk.", flush=True)
            code_from_llm = code2llm.strip()
        if long_block:
            code_from_llm = merge_function_reply(code2llm, code_from_llm)

    note_txt = extract_note(code2llm)
    parts[augment_idx] = f"\n{note_txt}{code_from_llm}\n"
    # prompt_log = f'# Parent Prompt: {template_path} Root Code: {input_filename}\n'
    # python_network_txt = prompt_log + '# --OPTION--'.join(parts)
    python_network_txt = '# --OPTION--'.join(parts)
    # Write the text to the file
    output_file = Path(output_filename)
    output_file.parent.mkdir(exist_ok=True, parents=True)
    output_file.write_text(python_network_txt)

        
    box_print(f"Python code saved to {os.path.basename(output_filename)}", print_bbox_len=120, new_line_end=False)
    print('Job Done')


    
if __name__ == "__main__":
    # Create the parser
    parser = argparse.ArgumentParser(description='Augment Python Network Script.')

    # Add arguments
    parser.add_argument('input_filename', type=str, help='Input file name')
    parser.add_argument('output_filename', type=str, help='Output file name')
    parser.add_argument('template_txt', type=str, help='Template txt')
    parser.add_argument('--llm_model', type=str, default=False, help='LLM Model Name')
    parser.add_argument('--top_p', type=float, default=0.15, help='Top P value for text generation')
    parser.add_argument('--temperature', type=float, default=0.1, help='Temperature value for text generation')
    parser.add_argument('--apply_quality_control', type=str2bool, default=False, help='Use LLM QC')
    parser.add_argument('--qiskit_rag', type=str2bool, default=False, help='Append per-mutation Qiskit RAG notes')
    parser.add_argument('--failure_log', type=str, default=None, help='JSONL of failed children (RAG error feedback)')

    # Parse the arguments
    args = parser.parse_args()
    

    # Call the function with the parsed arguments
    augment_network(input_filename=args.input_filename,
                    output_filename=args.output_filename,
                    template_txt=args.template_txt,
                    llm_model=args.llm_model,
                    top_p=args.top_p, 
                    temperature=args.temperature,
                    apply_quality_control=args.apply_quality_control,
                    qiskit_rag=args.qiskit_rag,
                    failure_log=args.failure_log,
                   )
