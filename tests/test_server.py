"""Tests for the visualizer server (server.py). Offline: live runs use the scripted fake LLM.

    .venv/bin/python -m pytest -q tests/test_server.py
"""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest
from langchain_core.messages import AIMessage

import server
from test_agent import ScriptedLLM, call

SAMPLE = [
    {"type": "question", "time": 1.0, "text": "How many friends does m1 have?"},
    {"type": "llm_call", "time": 2.0, "model": "fake", "response": {"content": "", "tool_calls": [
        {"name": "k_hop_neighborhood", "args": {"graph_id": "karate", "node": "m1", "k": 1}, "id": "c1"}]}},
    {"type": "tool_call", "time": 2.1, "name": "k_hop_neighborhood", "arguments": {"graph_id": "karate", "node": "m1", "k": 1},
     "output": {"status": "ok", "result": {"count": 16}, "summary": "16 nodes", "result_graph_id": "karate~1", "error": None}},
    {"type": "llm_call", "time": 3.0, "model": "fake", "response": {"content": "m1 has 16 friends.", "tool_calls": []}},
    {"type": "final_answer", "time": 3.1, "text": "m1 has 16 friends."},
]


@pytest.fixture
def traces(tmp_path, monkeypatch):
    (tmp_path / "fake").mkdir()
    (tmp_path / "fake" / "q1.jsonl").write_text("".join(json.dumps(e) + "\n" for e in SAMPLE))
    (tmp_path / "empty.jsonl").write_text("")  # no question: left out of the list
    monkeypatch.setattr(server, "TRACES", tmp_path)
    return tmp_path


def scripted(*replies):
    return lambda: ScriptedLLM(list(replies))


def test_info_lists_tools_graphs_and_questions():
    info = server.App().info()
    names = {t["name"] for t in info["tools"]}
    assert {"lookup_node", "k_hop_neighborhood", "shortest_path_weighted", "max_flow_min_cut"} <= names
    assert {g["graph_id"] for g in info["graphs"]} == {"airports", "karate", "lesmis", "courses", "projects"}
    assert len(info["questions"]) == 6
    assert all(t["folder"].endswith(("cs26e010", t["name"])) for t in info["tools"])
    assert "result_graph_id" in info["system_prompt"]


def test_saved_traces_are_listed_and_readable(traces):
    app = server.App()
    listed = app.list_traces()
    assert [t["path"] for t in listed] == ["fake/q1.jsonl"]
    assert listed[0]["tool_calls"] == 1 and listed[0]["answer"] == "m1 has 16 friends." and listed[0]["model"] == "fake"
    assert app.trace("fake/q1.jsonl") == SAMPLE


@pytest.mark.parametrize("bad", ["../server.py", "../../.env", "/etc/passwd", "fake/missing.jsonl", "fake"])
def test_only_jsonl_files_inside_traces_can_be_read(traces, bad):
    with pytest.raises(FileNotFoundError):
        server.App().trace(bad)


def test_small_graphs_are_drawn_whole_and_subgraph_ids_use_their_parent():
    g = server.App().graph("lesmis~3", ["c74"])
    assert g["graph_id"] == "lesmis" and g["whole"] and len(g["nodes"]) == 77 and len(g["edges"]) == 254
    assert {"id": "c74", "label": "Valjean"} in g["nodes"]


def test_big_graphs_are_drawn_only_around_the_focus_nodes():
    g = server.App().graph("airports", ["MAA", "DXB", "LIS", "NOPE"])
    assert not g["whole"] and g["total_nodes"] == 500
    assert sorted(n["id"] for n in g["nodes"]) == ["DXB", "LIS", "MAA"]  # unknown ids dropped
    assert {(e["source"], e["target"]) for e in g["edges"]} >= {("MAA", "DXB"), ("DXB", "LIS")}


def test_live_run_saves_a_trace_and_returns_its_events(traces):
    app = server.App(llm_factory=scripted(
        AIMessage(content="", tool_calls=[call("lookup_node", {"graph_id": "karate", "name": "instructor"})]),
        AIMessage(content="The instructor is m1."),
    ))
    r = app.run("Who is the instructor?")
    assert r["answer"] == "The instructor is m1."
    assert r["path"].startswith("live/") and (traces / r["path"]).is_file()
    assert [e["type"] for e in r["events"]] == ["question", "llm_call", "tool_call", "llm_call", "final_answer"]


def test_live_run_that_fails_still_returns_a_trace(traces):
    def broken():
        raise RuntimeError("429 RESOURCE_EXHAUSTED")
    r = server.App(llm_factory=broken).run("anything")
    assert r["answer"] is None
    assert [e["type"] for e in r["events"]][-2:] == ["error", "final_answer"]
    assert "RESOURCE_EXHAUSTED" in r["events"][-1]["text"]
    assert r["events"][-2]["model"] == r["model"] and r["model"]  # the page names the model that failed


def test_only_one_live_run_at_a_time(traces):
    app = server.App()
    app.run_lock.acquire()
    try:
        assert "Another live run" in app.run("anything")["error"]
    finally:
        app.run_lock.release()


def test_http_endpoints(traces):
    app = server.App(llm_factory=scripted(AIMessage(content="No tool can answer that.")))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def get(path):
        with urllib.request.urlopen(base + path) as r:
            return r.status, r.headers["Content-Type"], r.read()

    def post(path, body):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        status, kind, page = get("/")
        assert status == 200 and kind.startswith("text/html") and b"Graph Agent Visualizer" in page
        assert json.loads(get("/api/traces")[2])[0]["path"] == "fake/q1.jsonl"
        assert json.loads(get("/api/trace?path=fake/q1.jsonl")[2]) == SAMPLE
        assert json.loads(get("/api/graph?graph_id=karate&focus=m1")[2])["whole"]
        with pytest.raises(urllib.error.HTTPError) as err:
            get("/api/trace?path=../server.py")
        assert err.value.code == 404
        assert post("/api/run", {"question": "  "})[0] == 400
        status, body = post("/api/run", {"question": "Population of Chennai?"})
        assert status == 200 and body["answer"] == "No tool can answer that."
    finally:
        httpd.shutdown()
