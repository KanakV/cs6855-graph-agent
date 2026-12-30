"""Turn graph tool folders (tool.json + tool.py) into LangChain StructuredTools.

Same idea as the course's LangGraph demo loader (one folder = one tool, found automatically),
with two changes that graph tools need:

1. Graph tools are called as run(store, graph_id, ...), not run(**args). Every tool here is
   bound to ONE shared GraphStore. Sharing it matters: when a tool registers a subgraph and
   returns its id (result_graph_id, e.g. 'karate~1'), that subgraph must still exist when the
   next tool is called with that id.
2. The registry holds several implementations of the same tool
   (registry/tools/<tool_name>/<author>/). The LLM should see each tool name once, so we keep
   one implementation per name: the first author in `prefer`, else the first in sorted order.

The argument schema is the tool's own JSON schema from tool.json, cleaned to the keys every
provider accepts (the same cleaning Part A used). The tools validate their own inputs and
return {"status": "error", ...} for bad ones, so no second validation layer is added here.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from langchain_core.tools import StructuredTool

from graphkit import GraphStore, load_tool
from graphkit.contract import error
from graphkit.llm import _clean_schema

ROOT = Path(__file__).resolve().parent
DEFAULT_ROOTS = (ROOT / "infra_tools", ROOT / "registry" / "tools")


@dataclass
class Discovery:
    """Which folder was chosen for each tool name, and which were skipped as duplicates."""
    chosen: dict[str, Path] = field(default_factory=dict)
    skipped: dict[str, list[Path]] = field(default_factory=dict)


def discover(roots: Iterable[Path] = DEFAULT_ROOTS, prefer: Iterable[str] = ()) -> Discovery:
    """Find every tool folder under `roots` and pick one implementation per tool name."""
    by_name: dict[str, list[tuple[str, Path]]] = {}
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for manifest_path in sorted(root.rglob("tool.json")):
            folder = manifest_path.parent
            if not (folder / "tool.py").is_file():
                continue
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            by_name.setdefault(manifest["name"], []).append((str(manifest.get("author", "")), folder))

    rank = {author.lower(): i for i, author in enumerate(prefer)}
    found = Discovery()
    for name, options in sorted(by_name.items()):
        options.sort(key=lambda o: (rank.get(o[0].lower(), len(rank)), str(o[1])))
        found.chosen[name] = options[0][1]
        if len(options) > 1:
            found.skipped[name] = [folder for _, folder in options[1:]]
    return found


def to_structured_tool(folder: Path, store: GraphStore) -> StructuredTool:
    """Wrap one tool folder as a StructuredTool whose calls go to `store`."""
    tool = load_tool(folder)
    manifest = tool.manifest

    def call(**kwargs):
        # Drop arguments the model sent as null, so the tool's own defaults apply.
        args = {k: v for k, v in kwargs.items() if v is not None}
        try:
            return tool.run(store, **args)
        except Exception as exc:  # a registry tool should never crash; keep the agent alive if one does
            return error(f"Tool '{tool.name}' crashed with {type(exc).__name__}: {exc}. Try other arguments.")

    call.__name__ = tool.name
    return StructuredTool(
        name=tool.name,
        description=manifest["description"],
        func=call,
        args_schema=_clean_schema(manifest["parameters"]),
    )


def load_registry(store: GraphStore, roots: Iterable[Path] = DEFAULT_ROOTS,
                  prefer: Iterable[str] = ()) -> tuple[list[StructuredTool], Discovery]:
    """All tools under `roots` as StructuredTools bound to `store`, one per tool name."""
    found = discover(roots, prefer)
    return [to_structured_tool(folder, store) for folder in found.chosen.values()], found
