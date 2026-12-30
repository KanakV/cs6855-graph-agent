"""The required runner script according to the Course Project specification:

    python run_queries.py --queries <file> --out answers.json

Optional: --traces <folder> writes the trace files somewhere other than traces/ (default: traces),
e.g. to keep a test set's traces apart:

    python run_queries.py --queries queries_extra.json --out answers_extra.json --traces traces_extra

Features:
- Resume support: only skips entries with status 'answered', 'clarification_needed', or 'unsupported'.
  ANY query with status 'error' is NEVER skipped and will always be re-attempted.
- Incremental save: saves answers.json after EVERY single question.
- Smart TPM/RPM pacing: adds necessary delay so free tiers (Groq 12k TPM, Gemini 15 RPM) never get throttled.
- Automatic rate-limit retry: backs off and retries automatically if a 429/413 is hit.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from graphkit import GraphStore
from graphkit.trace import Trace
from loader import load_registry
from orchestrator import ask, build_agent, build_llm

ROOT = Path(__file__).resolve().parent


def parse_queries_file(path: Path) -> list[tuple[str, str]]:
    raw = path.read_text(encoding="utf-8").strip()
    queries = []

    if raw.startswith("["):
        try:
            data = json.loads(raw)
            for i, item in enumerate(data, 1):
                qid = item.get("query_id") or item.get("id") or f"q{i:02d}"
                qtext = item.get("question") or item.get("query") or item.get("text", "")
                if qtext:
                    queries.append((str(qid), str(qtext)))
            return queries
        except Exception:
            pass

    for i, line in enumerate(raw.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("{"):
            try:
                item = json.loads(line)
                qid = item.get("query_id") or item.get("id") or f"q{i:02d}"
                qtext = item.get("question") or item.get("query") or item.get("text", "")
                if qtext:
                    queries.append((str(qid), str(qtext)))
                continue
            except Exception:
                pass
        queries.append((f"q{i:02d}", line))
    return queries


def load_existing_results(out_path: Path) -> dict[str, dict]:
    """Load previously succeeded results from out_path so we can resume.

    ONLY keep entries that actually succeeded (status in 'answered', 'clarification_needed', 'unsupported').
    ANY query with status == 'error' or execution error in text is excluded so it runs again!
    """
    if not out_path.exists():
        return {}
    try:
        data = json.loads(out_path.read_text(encoding="utf-8"))
        valid = {}
        for item in data:
            qid = item.get("query_id")
            status = item.get("status")
            ans_txt = str(item.get("answer_text", ""))

            # If status is 'error', or the answer text contains execution/rate limit error, DO NOT keep it!
            if status == "error" or "execution error" in ans_txt.lower() or "error code" in ans_txt.lower():
                continue

            if qid and status in ("answered", "clarification_needed", "unsupported"):
                valid[qid] = item
        return valid
    except Exception:
        return {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queries", required=True, help="path to the input queries file")
    parser.add_argument("--out", default="answers.json", help="path to write answers.json (default: answers.json)")
    parser.add_argument("--model", help="override LLM_MODEL from environment")
    parser.add_argument("--delay", type=int, default=15, help="seconds to pause between queries to respect TPM limits (default: 15)")
    parser.add_argument("--force", action="store_true", help="re-run all queries even if already in out file")
    parser.add_argument("--traces", default="traces",
                        help="folder for the trace files, relative to this script (default: traces)")
    args = parser.parse_args()

    if args.model:
        os.environ["LLM_MODEL"] = args.model

    queries_path = Path(args.queries)
    if not queries_path.exists():
        sys.exit(f"Error: queries file '{queries_path}' does not exist.")

    queries = parse_queries_file(queries_path)
    print(f"Loaded {len(queries)} questions from {queries_path}")

    out_path = Path(args.out)
    existing_map = {} if args.force else load_existing_results(out_path)
    if existing_map:
        print(f"Found {len(existing_map)} valid answered questions in {out_path}. Any errors will be re-run!")

    store = GraphStore()
    tools, found = load_registry(store)
    llm = build_llm()

    traces_rel = args.traces.strip("/\\") or "traces"   # relative path written into trace_file
    traces_dir = ROOT / traces_rel
    traces_dir.mkdir(parents=True, exist_ok=True)
    print(f"Writing traces to {traces_dir}")

    results_dict = dict(existing_map)

    for qid, question in queries:
        if qid in results_dict and not args.force:
            print(f"Skipping [{qid}] (already successfully completed)")
            continue

        trace_file = traces_dir / f"{qid}.jsonl"
        trace = Trace(trace_file)
        app = build_agent(tools, llm, trace)
        print(f"\nProcessing [{qid}]: {question}")

        max_attempts = 5
        structured = None
        for attempt in range(1, max_attempts + 1):
            try:
                plain_answer, structured = ask(app, question, store, trace, query_id=qid, tools=tools)
                break
            except Exception as exc:
                err_msg = str(exc)
                is_throttle = any(k in err_msg.lower() for k in ("429", "413", "rate limit", "tpm", "tokens per minute", "resourceexhausted"))
                if is_throttle and attempt < max_attempts:
                    backoff = 35 * attempt
                    print(f"  [Rate / Token Limit Hit] Waiting {backoff}s for minute window to clear (attempt {attempt}/{max_attempts})...")
                    time.sleep(backoff)
                else:
                    trace.error(f"{type(exc).__name__}: {exc}")
                    structured = {
                        "query_id": qid,
                        "status": "error",
                        "answer_text": f"Execution error: {exc}",
                        "answer": {"type": "text", "value": str(exc)},
                        "tools_used": [],
                        "trace_file": f"{traces_rel}/{qid}.jsonl"
                    }
                    break

        structured["trace_file"] = f"{traces_rel}/{qid}.jsonl"
        results_dict[qid] = structured
        print(f"Status: {structured['status']} | Type: {structured['answer']['type']}")
        print(f"Answer: {structured['answer_text']}")

        # Save incrementally after each question so progress is never lost
        ordered_results = [results_dict[q[0]] for q in queries if q[0] in results_dict]
        out_path.write_text(json.dumps(ordered_results, indent=2), encoding="utf-8")

        # Pacing delay between queries
        if args.delay > 0:
            print(f"Pacing delay ({args.delay}s)...")
            time.sleep(args.delay)

    print(f"\nSuccessfully wrote {len(results_dict)} structured answers to {out_path.resolve()}")


if __name__ == "__main__":
    main()