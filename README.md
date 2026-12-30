# Graph agent (CS6855 group project, Group 12)

An LLM agent that answers questions about graphs by calling graph-algorithm tools, built with **LangGraph** the way the course demo ([LangGraph-Tool-Calling-Demo](https://github.com/kushaljgec2025/LangGraph-Tool-Calling-Demo)) shows. It loads every tool folder under `infra_tools/` and `registry/tools/`, gives them to Gemini, and runs the agent ⇄ tools loop until the model has an answer.

This is a first working version by S Naveen (CS26E010) with his three Assignment 3 tools. The rest of Group 12's tools, and later the class registry, drop into `registry/tools/` without code changes.

## How it works

```mermaid
flowchart LR
    START([question]) --> agent["agent node<br/>Gemini + tool schemas"]
    agent -->|tool calls| tools["tools node<br/>runs each tool on the shared GraphStore"]
    tools -->|ToolMessage results| agent
    agent -->|plain answer| END([final answer])
```

| File | What it does |
| --- | --- |
| `loader.py` | Finds tool folders (`tool.json` + `tool.py`), keeps one implementation per tool name, and wraps each as a LangChain `StructuredTool` bound to one shared `GraphStore`. |
| `orchestrator.py` | The LangGraph `StateGraph`: `agent` and `tools` nodes, `should_continue` routing, the system prompt, the step limit, the JSONL trace, and the LLM provider choice. |
| `run.py` | Command line: ask one question, or a file of questions. |
| `server.py`, `visualizer/index.html` | A local web page that replays any saved trace step by step, or runs a new question live (see below). |
| `tests/` | Offline tests with a scripted fake LLM (agent, loader, visualizer server): no API key or quota needed. |
| `graphkit/`, `data/`, `infra_tools/` | Copied unchanged from the Assignment 3 starter. |
| `registry/tools/` | Tool implementations, one folder per `<tool_name>/<author>/`. |

### What differs from the course demo, and why

1. **The graph store.** The demo calls tools as `run(**args)`. Graph tools are `run(store, graph_id, ...)`, so `loader.py` binds every tool to **one shared** `GraphStore`. It has to be shared: when `k_hop_neighborhood` registers a subgraph and returns `result_graph_id` (e.g. `lesmis~1`), the next tool must find that id in the same store. The system prompt tells the model it can pass that id on as `graph_id`.
2. **Duplicate tools.** The registry has several students' versions of the same tool. The LLM should see each name once, so `discover()` keeps one per name: preferred authors first (`PREFER` in `run.py`), otherwise the first in sorted order. `python run.py --tools` shows what was picked and what was skipped.
3. **Schemas.** The demo builds a Pydantic model from `tool.json`. Here the tool's own JSON schema is passed straight through (cleaned to keys every provider accepts, as in Part A). The tools already validate their inputs and return helpful errors, and arguments the model sends as `null` are dropped so tool defaults apply.
4. **Gemini 3 thought signatures.** For Gemini, the agent uses LangChain's Google client (`ChatGoogleGenerativeAI`, as the demo does), which carries Gemini 3's thought signatures between tool-calling turns. Any other provider (Groq, OpenRouter, Ollama) goes through the OpenAI-compatible client. Both read the same `.env` as Part A.
5. **Safety rails.** A step limit (`MAX_STEPS = 10` LLM calls); unknown tools and crashing tools return error messages the model can react to.
6. **Saving free-tier quota.** Gemini's free tier allows **20 requests per model per day**, and every retry counts. So the client retries a failed call only once (`MAX_RETRIES`), and if the model repeats a tool call with exactly the same arguments, it gets the earlier result back with a note telling it to answer instead of calling again. Each model has its own daily quota, so `--model` lets a run switch model when one is used up.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env    # then put your key in LLM_API_KEY
```

Never commit `.env`: it is in `.gitignore`.

## Use

```bash
.venv/bin/python run.py --tools
.venv/bin/python run.py "What is the shortest route by distance from Chennai to Lisbon?"
.venv/bin/python run.py --file questions.txt --only 2
.venv/bin/python run.py --file questions.txt --only 2 --model gemini-3.1-flash-lite
.venv/bin/python -m pytest -q
```

Each question's trace goes to `traces/q<N>.jsonl` (question, every LLM call, every tool call with its arguments and output, final answer), the same format as Part A.

## Visualizer

Like the course demo's "LangGraph Agent Visualizer", but for graph tools:

```bash
.venv/bin/python server.py      # then open http://localhost:8000
```

- **Replay** any saved trace (`traces/**/*.jsonl`) with play/pause and step buttons (or the arrow keys). Replays use **no API quota**. Each preset question marked "▶ saved" opens its best saved run.
- **Topology:** START → agent → should_continue → one box per loaded tool → back to agent, or → END. The active node and edge light up, and each tool shows how many times it ran.
- **Inspector:** the active node's input and output, the full AgentState message list at that step, a clickable timeline, and the tools with the system prompt the LLM sees.
- **Graph data:** the graph a tool ran on, with the nodes in its result, the arguments' nodes, a shortest path and min-cut edges highlighted. Subgraphs like `lesmis~1` are drawn on their parent. Graphs over 120 nodes (airports) show only the nodes the tool returned.
- **Run live** asks the real model (it asks you to confirm first, since each LLM call uses one of the 20 free requests a day) and saves the trace to `traces/live/`.

It uses only Python's standard library and listens on 127.0.0.1, so only your computer can open it. It reads only `.jsonl` files inside `traces/`.


## First results (1–2 Nov 2026)

| # | Question | Model | Tools the agent chose | Answer | Right? |
| --- | --- | --- | --- | --- | --- |
| 1 | Shortest route by distance, Chennai → Lisbon | gemini-3.8-flash | lookup_node ×2 → shortest_path_weighted | MAA → DXB → LIS, 9,071 km | ✓ |
| 2 | Max flow Chennai → Lisbon by airlines, and the bottleneck | gemini-3.1-flash-lite | lookup_node ×2 → max_flow_min_cut | 73; bottleneck is Chennai's 28 outgoing routes | ✓ |
| 3 | Members within two hops of the karate instructor | gemini-3.1-flash-lite | list_graphs → lookup_node → k_hop_neighborhood | 25 (16 at 1 hop, 9 at 2) | ✓ |
| 4 | Valjean → Javert inside Valjean's direct circle | gemini-3.1-flash-lite | lookup_node → k_hop_neighborhood → shortest_path_weighted **on `lesmis~1`** | c74 → c16 → c40, weight 2 (found, then re-checked until the quota ran out) | partly |
| 5 | Courses needed, directly or indirectly, before Operating Systems | gemini-3.1-flash-lite | lookup_node → k_hop_neighborhood (direction `in`, k=10) | CS101, CS102, CS202 (matches NetworkX `ancestors`) | ✓ |
| 6 | Population of Chennai (no tool can answer) | gemini-3.1-flash-lite | list_graphs → lookup_node → node_attributes | Says the data has no population; no guess | ✓ |

Traces are in `traces/<model>/`. What they show:
- **Chaining works.** In question 4 the model took the `result_graph_id` from `k_hop_neighborhood` (`lesmis~1`) and ran `shortest_path_weighted` inside that subgraph.
- **Models re-check.** After finding the answer to question 4, the model repeated the same call three times (trace lines 9–19). That led to the repeated-call guard above.
- **Wording matters.** Question 4 asks for the "strongest-weighted" path, but in `lesmis` a bigger weight means a stronger tie, while Dijkstra finds the *smallest* total. That mismatch is probably why the model kept checking. Questions for the final evaluation should match what each tool computes, or the agent needs a tool for "strongest" paths.
- **Saying no.** In question 6 the model checked the Chennai node's attributes before saying there is no population data, instead of guessing.
- **Free-tier errors.** Gemini sometimes answers 503/504 when busy; retries then use up the daily quota fast. On 2 Nov gemini-3.8-flash was overloaded, so questions 5 and 6 ran on gemini-3.1-flash-lite.

## Adding a teammate's tool

Copy their folder to `registry/tools/<tool_name>/<their_roll_number>/` (with `tool.py`, `tool.json`, `README.md`, `tests/`), then check it:

```bash
.venv/bin/python -m graphkit.validate registry/tools/<tool_name>/<their_roll_number>
.venv/bin/python -m pytest -q
.venv/bin/python run.py --tools
```

No change to the agent is needed. If two of you built the same tool, put the preferred author in `PREFER` in `run.py`.

## Group 12 tools

| Member | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Ruchir Rakesh (BE23B017) | ego_network | personalized_pagerank | motif_count |
| Cheripelly Karthik (CS23B081) | connected_components | hits | bipartite_matching |
| S Naveen (CS26E010) | k_hop_neighborhood ✓ | shortest_path_weighted ✓ | max_flow_min_cut ✓ |
| Kanak Kuldeep Varma (ED23B027) | ego_network | k_core | louvain |
| Lankalapalli Manoj (ME23B111) | k_hop_neighborhood | personalized_pagerank | louvain |

✓ = in this repo now.

## Tool Selection: PageRank and Personalized PageRank

The implementations for `pagerank` (`da50612d`) and `personalized_pagerank` (`e7c02e9e`) were chosen because they provide the option of choosing both weighted and unweighted graphs as inputs (via `weighted` and `use_weights` parameters).

On weighted graphs such as `airports` (where edge weights represent physical distance in km rather than affinity or capacity), PageRank and personalized PageRank produce different rankings depending on whether edge weights are considered. In particular, queries **q05** (*"What are the top 5 airports by PageRank?"*) and **q06** (*"Which 5 airports, other than Chennai itself, are most relevant to Chennai?"*) implicitly require unweighted graphs—evaluating purely structural connectivity rather than route distances—to match the gold standard rankings. Having implementations with an explicit toggle allows the agent to evaluate the network topology alone (unweighted) by default, while retaining the capability to compute distance- or weight-sensitive rankings when explicitly asked by the question.

