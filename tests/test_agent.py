"""Offline tests for the loader and the LangGraph agent. No API key or network needed:
a scripted fake LLM plays the model's part.

    .venv/bin/python -m pytest -q
"""
import json
import shutil
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from graphkit import GraphStore
from graphkit.llm import _clean_schema
from graphkit.trace import read_trace, Trace
from loader import ROOT, discover, load_registry, to_structured_tool
from orchestrator import ask, build_agent, system_prompt, text_of


class ScriptedLLM:
    """Stands in for a chat model: returns the scripted replies in order and records what it was sent.

    A reply can be a message, or a function of the messages so far (to use an earlier tool result).
    When the script runs out it keeps asking for list_graphs, like a model that never finishes.
    """

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []
        self.model = "scripted"

    def bind_tools(self, tools):
        self.bound = [t.name for t in tools]
        return self

    def invoke(self, messages):
        self.seen.append(list(messages))
        if not self.replies:
            return AIMessage(content="", tool_calls=[call("list_graphs", {})])
        reply = self.replies.pop(0)
        return reply(messages) if callable(reply) else reply


_ids = iter(range(10_000))


def call(name, args):
    return {"name": name, "args": args, "id": f"call_{next(_ids)}", "type": "tool_call"}


def tool_messages(llm):
    """The ToolMessages the model was shown, in order, as parsed JSON."""
    last = llm.seen[-1]
    return [json.loads(m.content) for m in last if isinstance(m, ToolMessage)]


@pytest.fixture
def store():
    return GraphStore()


@pytest.fixture
def tools(store):
    return load_registry(store, prefer=("cs26e010",))[0]


# ------------------------------------------------------------------ loader
def test_loads_the_infra_tools_and_our_three_tools(tools):
    names = {t.name for t in tools}
    assert {"list_graphs", "lookup_node", "node_attributes", "filter_nodes"} <= names
    assert {"k_hop_neighborhood", "shortest_path_weighted", "max_flow_min_cut"} <= names


def test_schema_sent_to_the_llm_is_the_manifest_schema(tools):
    for t in tools:
        folder = discover(prefer=("cs26e010",)).chosen[t.name]
        manifest = json.loads((folder / "tool.json").read_text())
        sent = convert_to_openai_tool(t)["function"]
        assert sent["name"] == manifest["name"]
        assert sent["description"] == manifest["description"]
        assert sent["parameters"] == _clean_schema(manifest["parameters"])


def test_one_implementation_per_tool_name_with_preferred_author(tmp_path):
    for author in ("aa00x000", "cs26e010", "zz99z999"):
        dest = tmp_path / "k_hop_neighborhood" / author
        shutil.copytree(ROOT / "registry/tools/k_hop_neighborhood/cs26e010", dest)
        manifest = json.loads((dest / "tool.json").read_text())
        manifest["author"] = author
        (dest / "tool.json").write_text(json.dumps(manifest))
    found = discover([tmp_path], prefer=("cs26e010",))
    assert found.chosen["k_hop_neighborhood"].name == "cs26e010"
    assert sorted(p.name for p in found.skipped["k_hop_neighborhood"]) == ["aa00x000", "zz99z999"]
    # With no preference, the first in sorted order wins.
    assert discover([tmp_path]).chosen["k_hop_neighborhood"].name == "aa00x000"


def test_null_arguments_fall_back_to_the_tool_defaults(tools):
    k_hop = next(t for t in tools if t.name == "k_hop_neighborhood")
    with_nulls = k_hop.invoke({"graph_id": "karate", "node": "m1", "k": None, "top_k": None, "direction": None})
    plain = k_hop.invoke({"graph_id": "karate", "node": "m1"})
    assert with_nulls["status"] == "ok" and with_nulls["result"] == plain["result"]


def test_a_crashing_tool_becomes_an_error_result(tmp_path, store):
    folder = tmp_path / "boom"
    folder.mkdir()
    (folder / "tool.json").write_text(json.dumps({
        "name": "boom", "description": "Always crashes; used to test the loader.",
        "parameters": {"type": "object", "properties": {"graph_id": {"type": "string", "description": "graph"}},
                       "required": ["graph_id"]}}))
    (folder / "tool.py").write_text("def run(store, graph_id, **params):\n    raise ValueError('kaput')\n")
    out = to_structured_tool(folder, store).invoke({"graph_id": "karate"})
    assert out["status"] == "error" and "kaput" in out["error"]


def test_tools_share_one_store_so_subgraphs_can_be_chained(tools, store):
    by_name = {t.name: t for t in tools}
    first = by_name["k_hop_neighborhood"].invoke({"graph_id": "lesmis", "node": "c74", "k": 1, "top_k": 100})
    sub_id = first["result_graph_id"]
    assert store.has_graph(sub_id)
    path = by_name["shortest_path_weighted"].invoke({"graph_id": sub_id, "source": "c74", "target": "c50"})
    assert path["status"] == "ok" and path["result"]["reachable"]
    assert all(p["id"] in store.get(sub_id).nodes() for p in path["result"]["path"])


# ------------------------------------------------------------------ agent loop
def test_full_question_with_lookup_then_tool_then_answer(tools, store, tmp_path):
    llm = ScriptedLLM([
        AIMessage(content="", tool_calls=[call("lookup_node", {"graph_id": "airports", "name": "Chennai"}),
                                          call("lookup_node", {"graph_id": "airports", "name": "Lisbon"})]),
        AIMessage(content="", tool_calls=[call("shortest_path_weighted",
                                               {"graph_id": "airports", "source": "MAA", "target": "LIS"})]),
        AIMessage(content="Chennai to Lisbon is 9,071 km via Dubai."),
    ])
    trace = Trace(tmp_path / "q.jsonl")
    answer = ask(build_agent(tools, llm, trace), "Shortest route from Chennai to Lisbon?", store, trace)
    assert answer == "Chennai to Lisbon is 9,071 km via Dubai."
    results = tool_messages(llm)
    assert results[0]["result"][0]["id"] == "MAA" and results[1]["result"][0]["id"] == "LIS"
    assert results[2]["result"]["distance"] == 9071.0
    types = [e["type"] for e in read_trace(tmp_path / "q.jsonl")]
    assert types == ["question", "llm_call", "tool_call", "tool_call", "llm_call", "tool_call", "llm_call", "final_answer"]


def test_unknown_tool_and_bad_arguments_go_back_to_the_model_as_errors(tools, store):
    llm = ScriptedLLM([
        AIMessage(content="", tool_calls=[call("pagerank", {"graph_id": "karate"}),
                                          call("k_hop_neighborhood", {"graph_id": "karate", "node": "Mr Hi"})]),
        AIMessage(content="I could not answer that."),
    ])
    ask(build_agent(tools, llm), "Who matters most?", store)
    unknown, bad_node = tool_messages(llm)
    assert unknown["status"] == "error" and "Unknown tool 'pagerank'" in unknown["error"]
    assert bad_node["status"] == "error" and "lookup_node" in bad_node["error"]


def test_the_model_can_chain_on_a_returned_subgraph(tools, store):
    def use_the_subgraph(messages):
        sub_id = json.loads(messages[-1].content)["result_graph_id"]  # from the k_hop result
        return AIMessage(content="", tool_calls=[call("max_flow_min_cut", {"graph_id": sub_id, "source": "m1", "sink": "m2"})])

    llm = ScriptedLLM([
        AIMessage(content="", tool_calls=[call("k_hop_neighborhood", {"graph_id": "karate", "node": "m1", "k": 1})]),
        use_the_subgraph,
        AIMessage(content="done"),
    ])
    assert ask(build_agent(tools, llm), "Bottleneck between m1 and m2 among m1's friends?", store) == "done"
    k_hop, flow = tool_messages(llm)
    assert k_hop["result_graph_id"].startswith("karate~")
    assert flow["status"] == "ok"
    # Inside m1's 1-hop neighbourhood the flow can only use m1's friends, so it is at most m1's degree there.
    assert 0 < flow["result"]["max_flow"] <= k_hop["result"]["count"]


def test_repeated_identical_call_returns_the_earlier_result_with_a_note(tools, store, tmp_path):
    same = {"graph_id": "lesmis", "source": "c74", "target": "c40"}
    reordered = {"target": "c40", "source": "c74", "graph_id": "lesmis"}  # same arguments, other order
    llm = ScriptedLLM([
        AIMessage(content="", tool_calls=[call("shortest_path_weighted", same)]),
        AIMessage(content="", tool_calls=[call("shortest_path_weighted", reordered)]),
        AIMessage(content="", tool_calls=[call("shortest_path_weighted", {**same, "ignore_direction": True})]),
        AIMessage(content="Valjean to Javert has weight 2."),
    ])
    trace = Trace(tmp_path / "rep.jsonl")
    ask(build_agent(tools, llm, trace), "Valjean to Javert?", store, trace)
    first, repeat, different = tool_messages(llm)
    assert "note" not in first
    assert repeat["note"].startswith("You already called this tool") and repeat["result"] == first["result"]
    assert "note" not in different  # other arguments are a new call


def test_step_limit_stops_a_model_that_never_answers(tools, store, tmp_path):
    llm = ScriptedLLM([])  # always asks for list_graphs again
    trace = Trace(tmp_path / "loop.jsonl")
    answer = ask(build_agent(tools, llm, trace), "Loop forever", store, trace, max_steps=3)
    assert answer.startswith("Stopped after 3 LLM calls")
    assert [e["type"] for e in read_trace(tmp_path / "loop.jsonl")].count("llm_call") <= 3


def test_system_prompt_lists_every_graph(store):
    prompt = system_prompt(store)
    for g in ("airports", "karate", "lesmis", "courses", "projects"):
        assert f"- {g} (" in prompt
    assert "result_graph_id" in prompt and "lookup_node" in prompt


def test_text_of_joins_gemini_content_parts():
    assert text_of(AIMessage(content=[{"type": "text", "text": "Hello "}, {"type": "text", "text": "world"}])) == "Hello world"
    assert text_of(AIMessage(content="  plain  ")) == "plain"
