"""The LangGraph agent: an LLM node and a tools node in a loop.

    START -> agent --(tool calls?)--> tools -> agent -> ... --(no tool calls)--> END

This matches the Course Project specification:
- a system prompt that lists the graphs and explains node ids and result_graph_id chaining,
- a step limit (MAX_STEPS LLM calls) so a confused model cannot loop forever,
- a persistent LLM response cache (.cache/llm_cache.json) to save quota on repeated calls,
- a concise pre-loop feasibility check that catches ambiguous names and unsupported questions early,
- a post-loop structured-answer step matching the exact schema required by the course:
    {
      "query_id": "...",
      "status": "answered" | "clarification_needed" | "unsupported" | "error",
      "answer_text": "...",
      "answer": {"type": "number"|"boolean"|"node"|"node_list"|"path"|"text", "value": ...},
      "tools_used": [...],
      "trace_file": "traces/q<N>.jsonl"
    }
- a grounding check verifying numbers match within 0.1% or node lists/paths come directly
  from tool outputs.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Annotated, Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages import messages_from_dict, messages_to_dict
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from graphkit import GraphStore
from graphkit.llm import GEMINI_BASE_URL, _load_dotenv, model_name
from graphkit.trace import Trace

MAX_STEPS = 6
MAX_RETRIES = 1

CACHE_FILE = Path(__file__).resolve().parent / ".cache" / "llm_cache.json"


# ------------------------------------------------------------------ LLM response caching
def _cache_key(model: str, messages: list[AnyMessage]) -> str:
    serialized = json.dumps(
        {"model": model, "messages": messages_to_dict(messages)},
        sort_keys=True,
        default=str
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _get_cached_response(key: str) -> AnyMessage | None:
    if not CACHE_FILE.exists():
        return None
    try:
        cache_data = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        if key in cache_data:
            msgs = messages_from_dict([cache_data[key]])
            return msgs[0] if msgs else None
    except Exception:
        return None
    return None


def _set_cached_response(key: str, message: AnyMessage) -> None:
    try:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        cache_data = {}
        if CACHE_FILE.exists():
            try:
                cache_data = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            except Exception:
                cache_data = {}
        cache_data[key] = messages_to_dict([message])[0]
        CACHE_FILE.write_text(json.dumps(cache_data, indent=2), encoding="utf-8")
    except Exception:
        pass


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def system_prompt(store: GraphStore) -> str:
    graphs = "\n".join(f"- {g['graph_id']} ({'directed' if g['directed'] else 'undirected'}, "
                       f"{'weighted' if g['weighted'] else 'unweighted'}, {g['nodes']} nodes): {g['description']}"
                       for g in store.list_graphs())
    return (
        "You answer questions about graphs by calling tools. Never guess a number or a name: every fact in "
        "your answer must come from a tool result.\n"
        "Rules:\n"
        "1. Pick the graph whose description fits the question.\n"
        "2. Tools take node ids, not names. When the question names a node (a person, airport, city, course), "
        "call lookup_node first and use the id it returns. If the best match is unclear, say so.\n"
        "3. Some tools return result_graph_id, the id of a subgraph they registered (like 'karate~1'). To run "
        "the next tool on just that subgraph, pass that id as graph_id.\n"
        "4. If a tool returns status 'error', read the message, fix the call and try again.\n"
        "5. If no tool can answer the question, say so instead of guessing.\n"
        "6. Edge weights: each graph's description says what its weights measure. Use them only when "
        "the question asks for something in that unit (e.g. 'by distance', 'total km', 'by number of "
        "airlines'); otherwise run the tool on the structure alone (weighted=false / use_weights=false, "
        "or the unweighted variant of the tool). Say in your answer which one you used.\n"
        "7. For options the question does not mention (direction, damping, normalisation, ...), use the "
        "tool's defaults. Do not call the same tool again with different settings to compare variants; "
        "answer from the first valid result.\n"
        "8. Ambiguity: do not silently pick one interpretation. Stop and ask for clarification (call no "
        "further tools, list the options) when (a) lookup_node returns several equally good matches for one "
        "name (e.g. a city with two airports, both score 1.0) and the question does not say which, or (b) the "
        "question asks for the shortest / closest / nearest without saying the measure on a graph where "
        "several make sense (e.g. fewest hops vs least total weight on a weighted graph).\n"
        "Finish with a short answer in plain sentences that states the numbers and names you used.\n"
        f"Available graphs:\n{graphs}\n"
    )


# ------------------------------------------------------------------ pre-loop feasibility check (compact prompt to stay under TPM)
# NOTE: this prompt goes through .format(question=...), so literal braces are written {{ }}.
FEASIBILITY_PROMPT = """\
Decide whether a question about our graph dataset can be answered with standard graph algorithms.
Available graphs: airports (routes, distances), karate (social network), lesmis (Les Misérables co-occurrences), courses (prerequisites), projects (student-project assignments).

Return ONLY JSON:
{{"feasibility": "ok"|"clarification_needed"|"unsupported", "reason": "short explanation"}}

IMPORTANT — be VERY PERMISSIVE. Only reject in clear-cut cases:
- "clarification_needed": The question names NO graph, entity, or metric AND is fundamentally ambiguous with no reasonable interpretation.
  - YES: "Which node is the most important?" (no graph, no metric)
  - YES: "How close are Marius and Cosette?" (no distance metric specified)
  - NO: "most relevant to Chennai" → personalized PageRank is a valid standard metric
  - NO: "instructor and administrator" → these are karate-club roles, lookup_node finds them
  - NO: "students assigned to projects" → projects graph has students
  - NO: "Indian airports MST" → minimum spanning tree is a standard graph algorithm
  - ALSO clarification_needed: "shortest" / "closest" / "nearest" with no measure stated where both hops
    and distance would make sense, or a city that has several airports when the question does not name one.
    Example: "What's the shortest route from London to Seoul?" (fewest flights or least km? which airport?)
- "unsupported": ONLY for facts completely outside graph data (prices, airline brand names, real-world schedules, planarity test).
  - YES: cheapest fare, which airline name, flights next Tuesday, is the network planar
- "ok": everything else — routes, paths, centrality, PageRank, flow, cliques, components, MST, matching, coloring, etc.
  When in doubt, return "ok" and let the agent try.

Question: {question}
"""


def _check_feasibility(question: str, llm, store: GraphStore, trace: Trace | None = None) -> dict | None:
    prompt = FEASIBILITY_PROMPT.format(question=question)
    try:
        # HumanMessage, not SystemMessage: Gemini rejects a request that has no user message, and the
        # old bare `except: pass` hid that error, so every question silently passed this check.
        response = llm.invoke([HumanMessage(prompt)])
        raw = text_of(response)
        parsed = _extract_json(raw)
        if trace:  # always log, so a check that never fires is visible in the trace
            trace.event("feasibility_check", result=parsed if parsed else {"unparsed": raw[:300]})
        if parsed and parsed.get("feasibility") in ("clarification_needed", "unsupported"):
            return parsed
    except Exception as exc:
        if trace:
            trace.event("feasibility_check", error=f"{type(exc).__name__}: {exc}")
    return None


# ------------------------------------------------------------------ structured answer (PDF Page 2 format)
# NOTE: this prompt is NOT passed through .format(), so its braces are single (what the model should see).
STRUCTURED_ANSWER_PROMPT = """\
Format the final answer from the conversation above into this JSON schema:

{
  "status": "answered" | "clarification_needed" | "unsupported" | "error",
  "answer_text": "Plain sentence summary",
  "answer": {
    "type": "number" | "boolean" | "node" | "node_list" | "path" | "text",
    "value": <extracted value>
  },
  "tools_used": ["<tool_name>", ...]
}

CRITICAL output rules:
- "number": a bare Python number, e.g. 42 or 0.4324
- "boolean": true or false (JSON lowercase)
- "node": a BARE node ID string — the raw IATA code or node id from the tool, e.g. "FRA" NOT "Frankfurt am Main Airport (FRA)..."
- "node_list": a list of BARE node IDs in ranked order, e.g. ["FRA", "CDG", "AMS", "LHR", "IST"] NOT airport names
- "path": a list of BARE node IDs, e.g. ["MAA", "DEL", "JFK"]
- "text": free-form text only when none of the above types apply
- If the conversation ends by asking the user to clarify (several matching nodes, or an unstated
  measure), status is "clarification_needed", answer type "text", and answer_text lists the options.
- "value" is never a sentence. For "which X ...?" or "who ...?" questions, including comparisons like
  "Which is higher, A or B, and by how much?", use type "node" with the winner's bare id (e.g. "DEL")
  and put the numbers and the difference in "answer_text".
Every fact in "answer.value" MUST come from tool results.
"""

WHICH_FIX = ("\nIMPORTANT: this question asks 'which' or 'who', so answer.type MUST be \"node\" (one bare id, "
             "e.g. the winner of a comparison) or \"node_list\". Never \"number\" or \"text\". Put numbers "
             "such as a difference in answer_text only.")


def _get_structured_answer(messages: list[AnyMessage], llm, trace: Trace | None = None,
                           extra: str = "") -> dict | None:
    try:
        # Keep only the essential messages (question + tool exchanges) to minimize token footprint
        clean_history = []
        for m in messages:
            if isinstance(m, (HumanMessage, ToolMessage)):
                clean_history.append(m)
            elif isinstance(m, AIMessage) and m.tool_calls:
                clean_history.append(m)
            elif isinstance(m, AIMessage):
                clean_history.append(AIMessage(content=text_of(m)))

        structured_msgs = clean_history + [HumanMessage(STRUCTURED_ANSWER_PROMPT + extra)]
        response = llm.invoke(structured_msgs)
        raw = text_of(response)
        parsed = _extract_json(raw)
        if parsed and "status" in parsed and "answer" in parsed:
            if trace:
                trace.event("structured_answer", answer=parsed)
            return parsed
    except Exception:
        pass
    return None


def _answer_type(structured: dict | None) -> str | None:
    return ((structured or {}).get("answer") or {}).get("type")


def _fix_which_answer(question: str, structured: dict | None, messages: list[AnyMessage], llm,
                      trace: Trace | None = None) -> dict | None:
    """'Which ...?' / 'Who ...?' questions must be answered with a node (or node list).

    If the formatter returned a number or text, ask it once more with an explicit correction; if it
    still refuses, take the first node id named in answer_text that a tool actually returned.
    """
    if not (structured and structured.get("status") == "answered"
            and re.match(r"^\s*(which|who)\b", question, re.I)
            and _answer_type(structured) not in ("node", "node_list", "path")):
        return structured

    retry = _get_structured_answer(messages, llm, trace, extra=WHICH_FIX)
    if _answer_type(retry) in ("node", "node_list"):
        return retry

    blob = " ".join(_collect_tool_outputs(messages))
    ids = [m for m in re.findall(r"\(([A-Za-z0-9_]+)\)", structured.get("answer_text", ""))
           if f'"id": "{m}"' in blob]
    if ids:
        structured["answer"] = {"type": "node", "value": ids[0]}
        if trace:
            trace.event("which_answer_fixed", answer=structured["answer"])
    return structured


def _ambiguous_lookups(question: str, messages: list[AnyMessage], structured: dict | None) -> list[tuple[str, list[str]]]:
    """Names for which lookup_node returned several equally good matches that the agent then silently
    chose between. Returns [(name, [tied ids]), ...]; empty when there is nothing ambiguous.

    A lookup counts only if (1) two or more matches share the top score, (2) they matched on a name/city,
    not a country, (3) the question names none of the tied ids itself (e.g. "New York JFK" is clear), and
    (4) the answer uses one of them, i.e. the agent picked one without being told which.
    """
    args_by_call = {}
    for m in messages:
        for c in getattr(m, "tool_calls", None) or []:
            args_by_call[c["id"]] = c.get("args") or {}
    ans_val = json.dumps(((structured or {}).get("answer") or {}).get("value"))
    words = set(re.findall(r"[A-Za-z0-9_]+", question))
    found = []
    for m in messages:
        if not (isinstance(m, ToolMessage) and m.name == "lookup_node"):
            continue
        try:
            res = json.loads(m.content).get("result") or []
        except (ValueError, AttributeError):
            continue
        res = [r for r in res if isinstance(r, dict) and "id" in r and r.get("matched_on") != "country"]
        if len(res) < 2:
            continue
        top = max(r.get("score", 0) for r in res)
        tied = [r["id"] for r in res if r.get("score", 0) == top]
        if len(tied) >= 2 and not (set(tied) & words) and any(f'"{t}"' in ans_val for t in tied):
            found.append((str(args_by_call.get(m.tool_call_id, {}).get("name", "?")), tied))
    return found


def _collect_tool_outputs(messages: list[AnyMessage]) -> list[str]:
    return [m.content for m in messages if isinstance(m, ToolMessage)]


def _ground_check(structured: dict, tool_outputs: list[str]) -> bool:
    ans = structured.get("answer") or {}
    val = ans.get("value") if isinstance(ans, dict) else structured.get("value")
    val_type = ans.get("type") if isinstance(ans, dict) else structured.get("type")

    if val is None or val_type == "text":
        return True

    blob = " ".join(tool_outputs)

    if val_type == "boolean":
        return str(val).lower() in blob.lower()

    if val_type == "number":
        try:
            target_num = float(val)
        except (ValueError, TypeError):
            return str(val) in blob

        for match in re.findall(r"-?\d+(?:\.\d+)?", blob):
            try:
                candidate = float(match)
                denom = max(1.0, abs(target_num))
                if abs(candidate - target_num) / denom <= 0.001:
                    return True
            except ValueError:
                continue
        return False

    if val_type in ("node", "path", "node_list"):
        if isinstance(val, str):
            return val in blob
        if isinstance(val, list):
            if not val:
                return True
            return all(str(n) in blob for n in val)

    return True


def _extract_json(text: str) -> dict | None:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text)
        text = text.strip()
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        pass
    for match in re.finditer(r"\{[\s\S]*\}", text):
        try:
            return json.loads(match.group())
        except (json.JSONDecodeError, ValueError):
            continue
    return None


def _trace_file(trace: Trace | None) -> str:
    """Relative path as the course spec requires: traces/q<N>.jsonl."""
    return f"traces/{trace.path.name}" if trace else ""


def build_llm(temperature: float = 0.0):
    _load_dotenv()
    key = os.environ.get("LLM_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("Set LLM_API_KEY in .env (see .env.example). Never put the key in code.")
    base_url = os.environ.get("LLM_BASE_URL", GEMINI_BASE_URL)
    if "generativelanguage.googleapis.com" in base_url:
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model_name(), google_api_key=key, temperature=temperature,
                                      max_retries=MAX_RETRIES, timeout=120)
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=model_name(), api_key=key, base_url=base_url, temperature=temperature,
                      max_retries=MAX_RETRIES, timeout=120)


def build_agent(tools: list, llm, trace: Trace | None = None):
    tool_map = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)
    model = getattr(llm, "model", None) or getattr(llm, "model_name", None) or type(llm).__name__

    def agent_node(state: AgentState):
        msgs = state["messages"]
        cache_k = _cache_key(str(model), msgs)
        cached = _get_cached_response(cache_k)
        if cached is not None:
            response = cached
        else:
            response = llm_with_tools.invoke(msgs)
            _set_cached_response(cache_k, response)

        if trace:
            trace.llm_call(str(model), response)
        return {"messages": [response]}

    def earlier_results(messages) -> dict:
        calls = {}
        for m in messages:
            for c in getattr(m, "tool_calls", None) or []:
                calls[c["id"]] = (c["name"], json.dumps(c.get("args") or {}, sort_keys=True))
        return {calls[m.tool_call_id]: json.loads(m.content)
                for m in messages if isinstance(m, ToolMessage) and m.tool_call_id in calls}

    def tool_node(state: AgentState):
        tool_messages = []
        done = earlier_results(state["messages"][:-1])
        for call in state["messages"][-1].tool_calls:
            name, args = call["name"], call.get("args") or {}
            key = (name, json.dumps(args, sort_keys=True))
            tool = tool_map.get(name)
            if key in done:
                output = dict(done[key])
                output["note"] = ("You already called this tool with exactly these arguments; this is the same "
                                  "result. Tools are deterministic, so do not call it again: answer from it.")
            elif tool is None:
                output = {"status": "error", "error": f"Unknown tool '{name}'. Available tools: {', '.join(tool_map)}."}
            else:
                try:
                    output = tool.invoke(args)
                except Exception as exc:
                    output = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            if trace:
                trace.tool_call(name, args, output)
            tool_messages.append(ToolMessage(content=json.dumps(output), name=name, tool_call_id=call["id"]))
        return {"messages": tool_messages}

    def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else END

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tool_node)
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", should_continue, ["tools", END])
    workflow.add_edge("tools", "agent")
    return workflow.compile()


def text_of(message) -> str:
    content = message.content
    if isinstance(content, list):
        content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return (content or "").strip()


def ask(app, question: str, store: GraphStore, trace: Trace | None = None,
        max_steps: int = MAX_STEPS, query_id: str | None = None,
        tools: list | None = None, llm=None) -> tuple[str, dict]:
    """Run one question through the compiled agent and return (final_answer_text, structured_dict).

    Parameters
    ----------
    app:       Compiled LangGraph agent (from build_agent).
    question:  Natural-language question to answer.
    store:     Shared GraphStore; must be the same one tools were bound to.
    trace:     Optional Trace for JSONL logging.
    max_steps: Maximum number of LLM calls before giving up.
    query_id:  Query identifier (e.g. "q01") written into the structured output.
    tools:     Tool list (unused at runtime, kept for signature compatibility).
    llm:       Optional pre-built LLM. When None, build_llm() is called.
               Pass a fake LLM in tests to avoid real API calls.
    """
    if trace:
        trace.question(question)

    # Use caller-supplied LLM or build a fresh one from environment variables.
    raw_llm = llm if llm is not None else build_llm()

    # 1. Feasibility Pre-Check (fast & light)
    rejection = _check_feasibility(question, raw_llm, store, trace)
    if rejection:
        stat = rejection.get("feasibility", "unsupported")
        reason = rejection.get("reason", "Question cannot be answered with current tools.")
        structured = {
            "query_id": query_id or "q",
            "status": stat,
            "answer_text": reason,
            "answer": {"type": "text", "value": reason},
            "tools_used": [],
            "trace_file": _trace_file(trace)
        }
        if trace:
            trace.final_answer(reason)
            trace.event("structured_answer", answer=structured)
        return reason, structured

    # 2. Agent Execution Loop
    state = {"messages": [SystemMessage(system_prompt(store)), HumanMessage(question)]}
    try:
        result = app.invoke(state, config={"recursion_limit": 2 * max_steps})
        messages = result["messages"]
        plain_answer = text_of(messages[-1])
    except GraphRecursionError:
        plain_answer = f"Stopped after {max_steps} LLM calls without a final answer."
        messages = state["messages"]
        if trace:
            trace.error(plain_answer)
            trace.final_answer(plain_answer)
        structured = {
            "query_id": query_id or "q",
            "status": "error",
            "answer_text": plain_answer,
            "answer": {"type": "text", "value": plain_answer},
            "tools_used": [],
            "trace_file": _trace_file(trace)
        }
        return plain_answer, structured

    # Extract all tools that were actually invoked in this conversation
    used_tools = []
    for m in messages:
        if isinstance(m, ToolMessage) and m.name and m.name not in used_tools:
            used_tools.append(m.name)

    # 3. Post-Loop Structured Answer Formatter
    structured = _get_structured_answer(messages, raw_llm, trace)
    structured = _fix_which_answer(question, structured, messages, raw_llm, trace)
    if not structured:
        structured = {
            "query_id": query_id or "q",
            "status": "answered" if used_tools else "unsupported",
            "answer_text": plain_answer,
            "answer": {"type": "text", "value": plain_answer},
            "tools_used": used_tools,
            "trace_file": _trace_file(trace)
        }
    else:
        structured["query_id"] = query_id or "q"
        structured["trace_file"] = _trace_file(trace)
        if not structured.get("tools_used"):
            structured["tools_used"] = used_tools

    # 3b. Ambiguity check: the agent picked one of several equally good node matches without being told which
    ambiguous = _ambiguous_lookups(question, messages, structured) if structured.get("status") == "answered" else []
    if ambiguous:
        options = "; ".join(f"'{name}' matches {', '.join(ids)} equally" for name, ids in ambiguous)
        text = f"The question is ambiguous: {options}. Which one do you mean?"
        structured["status"] = "clarification_needed"
        structured["answer_text"] = text
        structured["answer"] = {"type": "text", "value": text}
        if trace:
            trace.event("ambiguous_lookup", options=[{"name": n, "ids": i} for n, i in ambiguous])

    # 4. Grounding Check
    tool_outputs = _collect_tool_outputs(messages)
    if structured.get("status") == "answered" and tool_outputs:
        if not _ground_check(structured, tool_outputs):
            structured["status"] = "error"
            structured["answer_text"] = f"[Grounding Failed] {structured.get('answer_text', plain_answer)}"
            if trace:
                trace.event("grounding_failed", structured_answer=structured)

    if trace:
        trace.final_answer(plain_answer)
        trace.event("structured_answer", answer=structured)

    return plain_answer, structured