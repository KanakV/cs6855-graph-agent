"""Ask the graph agent questions from the command line.

    python run.py "What is the shortest route by distance from Chennai to Lisbon?"
    python run.py --file questions.txt            # one question per line, '#' lines ignored
    python run.py --file questions.txt --only 2   # just question 2 (saves free-tier quota)
    python run.py --tools                         # list the tools the agent can use

Each question's trace is written to traces/q<N>.jsonl (same format as Part A).
"""
import argparse
import json
import os
import sys
from pathlib import Path

from graphkit import GraphStore
from graphkit.trace import Trace
from loader import load_registry
from orchestrator import ask, build_agent, build_llm

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?", help="a question to ask")
    parser.add_argument("--file", help="a file with one question per line")
    parser.add_argument("--only", type=int, help="with --file: ask only question number N")
    parser.add_argument("--tools", action="store_true", help="list the tools and exit")
    parser.add_argument("--model", help="use this model instead of LLM_MODEL from .env "
                                        "(each Gemini model has its own free daily quota)")
    args = parser.parse_args()
    if args.model:
        os.environ["LLM_MODEL"] = args.model

    store = GraphStore()
    tools, found = load_registry(store)
    if args.tools:
        for t in tools:
            print(f"{t.name:28} {found.chosen[t.name].relative_to(ROOT)}")
        for name, folders in found.skipped.items():
            print(f"  (skipped duplicate {name}: {', '.join(str(f.relative_to(ROOT)) for f in folders)})")
        return

    if args.file:
        lines = Path(args.file).read_text(encoding="utf-8").splitlines()
        questions = [q.strip() for q in lines if q.strip() and not q.lstrip().startswith("#")]
    elif args.question:
        questions = [args.question]
    else:
        parser.error("give a question, or --file")

    llm = build_llm()
    for i, question in enumerate(questions, 1):
        if args.only and i != args.only:
            continue
        qid = f"q{i:02d}"
        trace = Trace(ROOT / "traces" / f"{qid}.jsonl")
        app = build_agent(tools, llm, trace)
        try:
            answer_text, structured = ask(app, question, store, trace, query_id=qid, tools=tools)
        except Exception as exc:  # e.g. the provider's daily quota is used up
            trace.error(f"{type(exc).__name__}: {exc}")
            answer_text = f"ERROR: {type(exc).__name__}: {exc}"
            structured = {"query_id": qid, "status": "error", "answer_text": answer_text, "tools_used": [], "trace_file": f"traces/{qid}.jsonl"}
        
        # Ensure relative path as required by PDF spec
        structured["trace_file"] = f"traces/{qid}.jsonl"
        
        print(f"Q{i}: {question}\nA{i}: {answer_text}")
        if structured:
            print(f"    Structured: {json.dumps(structured, default=str)}")
        print()
        sys.stdout.flush()


if __name__ == "__main__":
    main()
