#!/usr/bin/env python3
"""Build answers.json from existing traces, without calling the LLM again.

    python compile_answers.py                         # traces/*.jsonl -> answers.json
    python compile_answers.py --traces traces --out answers.json

Each trace's LAST "structured_answer" event is the final answer for that question (an earlier one,
if any, is the formatter's first attempt before the which/ambiguity/grounding checks).
"""
import argparse
import json
from pathlib import Path

FIELDS = ("query_id", "status", "answer_text", "answer", "tools_used", "trace_file")


def final_answer(trace: Path) -> dict | None:
    last = None
    for line in trace.read_text(encoding="utf-8").splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "structured_answer" and isinstance(ev.get("answer"), dict):
            last = ev["answer"]
    return last


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", default="traces")
    ap.add_argument("--out", default="answers.json")
    args = ap.parse_args()

    answers, missing = [], []
    for trace in sorted(Path(args.traces).glob("q*.jsonl")):
        ans = final_answer(trace)
        if ans is None:
            missing.append(trace.name)
            continue
        ans = dict(ans)
        ans["query_id"] = ans.get("query_id") or trace.stem
        ans["trace_file"] = f"{args.traces}/{trace.name}"   # relative, as the course requires
        answers.append({k: ans.get(k) for k in FIELDS})

    Path(args.out).write_text(json.dumps(answers, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(answers)} answers to {args.out}.")
    for a in answers:
        print(f"  {a['query_id']}: {a['status']:<21} {json.dumps((a.get('answer') or {}).get('value'))[:60]}")
    if missing:
        print(f"No final answer in: {', '.join(missing)} (the run crashed or stopped early; rerun those).")


if __name__ == "__main__":
    main()