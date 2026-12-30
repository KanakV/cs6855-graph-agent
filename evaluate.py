"""Evaluation script that compares answers.json against queries_public.json
according to the course grading rules:
- Status matching (answered, clarification_needed, unsupported, error)
- Numbers matched within 0.1% tolerance
- Node lists compared as sets or ranked in order
- Paths compared in exact sequence
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def compare_values(actual, expected, val_type: str) -> tuple[bool, str]:
    if expected is None:
        return True, "No specific value required"

    if val_type == "number":
        try:
            a_num = float(actual)
            e_num = float(expected)
            denom = max(1.0, abs(e_num))
            rel_err = abs(a_num - e_num) / denom
            if rel_err <= 0.001:  # 0.1% tolerance
                return True, f"Match (rel_err: {rel_err:.4%})"
            return False, f"Number mismatch: got {a_num}, expected {e_num} (rel_err: {rel_err:.4%})"
        except Exception as e:
            return False, f"Could not parse as float: {e}"

    if val_type == "boolean":
        return str(actual).lower() == str(expected).lower(), f"Boolean got {actual}, expected {expected}"

    if val_type == "node":
        return str(actual).strip().lower() == str(expected).strip().lower(), f"Node got {actual}, expected {expected}"

    if val_type == "node_list":
        if isinstance(actual, str):
            actual = [x.strip() for x in actual.split(",") if x.strip()]
        if isinstance(expected, str):
            expected = [x.strip() for x in expected.split(",") if x.strip()]
        
        # Check order or set match
        actual_clean = [str(x).strip().lower() for x in actual]
        expected_clean = [str(x).strip().lower() for x in expected]
        
        if actual_clean == expected_clean:
            return True, "Exact ordered match"
        if set(actual_clean) == set(expected_clean):
            return True, "Set match (order differed)"
        return False, f"List mismatch: got {actual}, expected {expected}"

    if val_type == "path":
        if isinstance(actual, str):
            actual = [x.strip() for x in actual.replace("→", "->").split("->") if x.strip()]
        if isinstance(expected, str):
            expected = [x.strip() for x in expected.replace("→", "->").split("->") if x.strip()]
        
        actual_clean = [str(x).strip().lower() for x in actual]
        expected_clean = [str(x).strip().lower() for x in expected]
        if actual_clean == expected_clean:
            return True, "Path matched"
        return False, f"Path mismatch: got {actual}, expected {expected}"

    return True, "Text / unconstrained"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", default="answers.json", help="answers.json to evaluate")
    parser.add_argument("--gold", default="queries_public.json", help="gold standard dataset")
    args = parser.parse_args()

    answers_path = Path(args.answers)
    gold_path = Path(args.gold)

    if not answers_path.exists():
        sys.exit(f"Answers file not found: {answers_path}")
    if not gold_path.exists():
        sys.exit(f"Gold file not found: {gold_path}")

    answers_list = json.loads(answers_path.read_text(encoding="utf-8"))
    gold_list = json.loads(gold_path.read_text(encoding="utf-8"))

    ans_by_id = {a["query_id"]: a for a in answers_list}

    print("=" * 80)
    print(f"{'QID':<5} {'Status Match':<14} {'Value Match':<14} {'Detail':<45}")
    print("=" * 80)

    status_correct = 0
    value_correct = 0
    total = len(gold_list)

    for item in gold_list:
        qid = item["query_id"]
        exp_status = item["expected_status"]
        exp_val = item["expected_answer"]
        val_type = item["answer_type"]

        if qid not in ans_by_id:
            print(f"{qid:<5} {'MISSING':<14} {'MISSING':<14} Not in answers.json")
            continue

        actual_entry = ans_by_id[qid]
        actual_status = actual_entry.get("status")
        actual_val = actual_entry.get("answer", {}).get("value")

        s_ok = (actual_status == exp_status)
        if s_ok:
            status_correct += 1

        v_ok, detail = compare_values(actual_val, exp_val, val_type)
        if s_ok and v_ok:
            value_correct += 1

        s_str = "PASS" if s_ok else f"FAIL ({actual_status})"
        v_str = "PASS" if v_ok else "FAIL"

        print(f"{qid:<5} {s_str:<14} {v_str:<14} {detail[:45]}")

    print("=" * 80)
    print(f"Summary:")
    print(f"  Status Accuracy: {status_correct}/{total} ({status_correct/total:.1%})")
    print(f"  Full Accuracy:   {value_correct}/{total} ({value_correct/total:.1%})")
    print("=" * 80)


if __name__ == "__main__":
    main()

