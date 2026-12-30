"""A local web page that shows the agent working, like the course demo's LangGraph visualizer.

    .venv/bin/python server.py            # then open http://localhost:8000
    .venv/bin/python server.py --port 8010

The page replays any saved trace (traces/**/*.jsonl) step by step: which node is active, what the
LLM decided, which tool ran with which arguments, what it returned, and which graph nodes it touched.
Replays use no API quota. "Run live" asks the real model and saves a new trace under traces/live/.

Python standard library only (no web framework). It listens on 127.0.0.1, so only this computer
can open it.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from graphkit import GraphStore
from graphkit.llm import _load_dotenv, model_name
from graphkit.store import GraphNotFound
from graphkit.trace import Trace, read_trace
from loader import load_registry
from orchestrator import ask, build_agent, build_llm, system_prompt

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "visualizer" / "index.html"
TRACES = ROOT / "traces"
DRAW_WHOLE_GRAPH = 120  # graphs up to this many nodes are drawn whole; bigger ones only around the touched nodes
MAX_DRAWN_NODES = 150


class App:
    """Everything the HTTP handler needs: the tools, the graph store, and one lock for live runs."""

    def __init__(self, llm_factory=build_llm):
        self.store = GraphStore()
        self.tools, self.found = load_registry(self.store)
        self.llm_factory = llm_factory
        self.run_lock = threading.Lock()  # one live run at a time: the free tier is small

    # ------------------------------------------------------------ read-only views
    def info(self) -> dict:
        _load_dotenv()
        questions = ROOT / "questions.txt"
        return {
            "model": model_name(),
            "live_available": bool(os.environ.get("LLM_API_KEY") or os.environ.get("GEMINI_API_KEY")),
            "tools": [{"name": t.name, "description": t.description,
                       "folder": str(self.found.chosen[t.name].relative_to(ROOT)),
                       "parameters": t.args_schema if isinstance(t.args_schema, dict) else {}}
                      for t in self.tools],
            "skipped": {n: [str(p.relative_to(ROOT)) for p in ps] for n, ps in self.found.skipped.items()},
            "graphs": [g for g in self.store.list_graphs() if g["parent_id"] is None],
            "questions": [q.strip() for q in questions.read_text(encoding="utf-8").splitlines()
                          if q.strip() and not q.lstrip().startswith("#")] if questions.exists() else [],
            "system_prompt": system_prompt(GraphStore()),
        }

    def list_traces(self) -> list[dict]:
        out = []
        for path in sorted(TRACES.rglob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                events = read_trace(path)
            except (OSError, ValueError):
                continue
            question = next((e.get("text") for e in events if e["type"] == "question"), None)
            if not question:
                continue
            answer = next((e.get("text") for e in reversed(events) if e["type"] == "final_answer"), None)
            model = next((e.get("model") for e in events if e["type"] in ("llm_call", "error") and e.get("model")), None)
            if not model and path.parent.name != "live":
                model = path.parent.name  # traces/<model>/qN.jsonl
            out.append({"path": path.relative_to(TRACES).as_posix(), "question": question, "answer": answer,
                        "model": model,
                        "tool_calls": sum(e["type"] == "tool_call" for e in events),
                        "errors": sum(e["type"] == "error" for e in events)})
        return out

    def trace(self, rel: str) -> list[dict]:
        path = (TRACES / rel).resolve()
        if TRACES.resolve() not in path.parents or path.suffix != ".jsonl" or not path.is_file():
            raise FileNotFoundError(rel)  # only files inside traces/ can be read
        return read_trace(path)

    def graph(self, graph_id: str, focus: list[str]) -> dict:
        """Nodes and edges to draw for this graph. Subgraph ids like 'lesmis~1' are drawn on their
        parent dataset, since a replay's subgraphs only existed in the run that made them."""
        base = graph_id.split("~")[0]
        g = self.store.get(base)
        if g.number_of_nodes() <= DRAW_WHOLE_GRAPH:
            keep = list(g.nodes())
        else:
            keep = [n for n in dict.fromkeys(focus) if g.has_node(n)][:MAX_DRAWN_NODES]
        kept = set(keep)
        edges = [{"source": u, "target": v, "weight": w} for u, v, w in g.edges() if u in kept and v in kept]
        return {"graph_id": base, "directed": g.directed, "weighted": g.weighted,
                "whole": len(keep) == g.number_of_nodes(), "total_nodes": g.number_of_nodes(),
                "nodes": [{"id": n, "label": g.label(n)} for n in keep], "edges": edges}

    # ------------------------------------------------------------ live run
    def run(self, question: str, model: str | None = None) -> dict:
        if not self.run_lock.acquire(blocking=False):
            return {"error": "Another live run is still going. Wait for it to finish."}
        try:
            if model:
                os.environ["LLM_MODEL"] = model
            stamp = time.strftime("%Y%m%d-%H%M%S")
            path = TRACES / "live" / f"{stamp}.jsonl"
            trace = Trace(path)
            store = GraphStore()  # a fresh store per run, like run.py, so subgraph ids start at ~1
            tools, _ = load_registry(store)
            try:
                answer, structured = ask(build_agent(tools, self.llm_factory(), trace), question, store, trace)
            except Exception as exc:  # quota, network, bad key: show it on the page
                trace.event("error", message=f"{type(exc).__name__}: {exc}", model=model_name())
                trace.final_answer(f"ERROR: {type(exc).__name__}: {exc}")
                answer = None
            return {"path": path.relative_to(TRACES).as_posix(), "answer": answer, "model": model_name(),
                    "events": read_trace(path)}
        finally:
            self.run_lock.release()


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, status: int = 200) -> None:
            self._send(status, json.dumps(data, default=str).encode(), "application/json")

        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path in ("/", "/index.html"):
                    self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                elif url.path == "/api/info":
                    self._json(app.info())
                elif url.path == "/api/traces":
                    self._json(app.list_traces())
                elif url.path == "/api/trace":
                    self._json(app.trace(q.get("path", "")))
                elif url.path == "/api/graph":
                    focus = [n for n in q.get("focus", "").split(",") if n]
                    self._json(app.graph(q.get("graph_id", ""), focus))
                else:
                    self._json({"error": "not found"}, 404)
            except (FileNotFoundError, GraphNotFound) as exc:
                self._json({"error": f"not found: {exc}"}, 404)

        def do_POST(self):
            if urlparse(self.path).path != "/api/run":
                return self._json({"error": "not found"}, 404)
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except ValueError:
                return self._json({"error": "body must be JSON"}, 400)
            question = str(body.get("question", "")).strip()
            if not question:
                return self._json({"error": "question is empty"}, 400)
            result = app.run(question, body.get("model") or None)
            self._json(result, 409 if "events" not in result else 200)

        def log_message(self, fmt, *args):  # quieter console: just method and path
            print(f"{self.command} {self.path.split('?')[0]} -> {args[1] if len(args) > 1 else ''}")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(App()))
    print(f"Graph agent visualizer on http://localhost:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
