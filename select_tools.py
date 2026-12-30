#!/usr/bin/env python3
"""Pick the best implementation of every tool in the class registry, by testing.

    python select_tools.py --source registry_all/tools                 # test, write selected_tools.json
    python select_tools.py --source registry_all/tools --install       # ...and copy the winners to registry/tools/
    python select_tools.py --source registry_all/tools --only pagerank louvain   # a few tools while debugging

Edge weights: on weighted graphs some tools (PageRank, personalized PageRank) give different answers
with and without weights, and which one is right depends on the question. So weight-sensitive tools
are tested BOTH ways on airports (weighted=True and weighted=False). An implementation that can only
do one of the two passes half of those cases; one with a switch can pass all of them. Neither mode
is preferred over the other.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import signal
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import networkx as nx  # reference only: allowed in tests, banned inside tool.py

from graphkit import GraphStore, load_tool
from graphkit.contract import MAX_OUTPUT_BYTES, TIME_LIMIT_SECONDS
from graphkit.testing import to_networkx
from graphkit.validate import validate

ROOT = Path(__file__).resolve().parent


# ------------------------------------------------------------------ reading results (key-agnostic)
def walk(obj):
    yield obj
    if isinstance(obj, dict):
        for v in obj.values():
            yield from walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk(v)


def numbers(res) -> list[float]:
    return [x for x in walk(res) if isinstance(x, (int, float)) and not isinstance(x, bool)]


def has_num(res, want: float, rel: float = 1e-3) -> bool:
    return any(abs(x - want) <= max(1e-6, rel * abs(want)) for x in numbers(res))


def id_lists(res):
    """Every list in the result that holds node ids (strings or {'id': ...} dicts), as plain id lists."""
    for x in walk(res):
        if isinstance(x, list) and x:
            ids = [e["id"] if isinstance(e, dict) and "id" in e else e for e in x]
            if all(isinstance(i, str) for i in ids):
                yield ids


def flat_items(res):
    for x in walk(res):
        if isinstance(x, dict):
            yield from x.items()


def has_set(res, want) -> bool:
    want = set(want)
    return any(set(l) == want for l in id_lists(res))


def sub_nodes(c) -> set | None:
    rgid = c.out.get("result_graph_id")
    return set(c.store.get(rgid).nodes()) if rgid and c.store.has_graph(rgid) else None


def bool_is(keys: tuple[str, ...], want: bool):
    """The boolean stored under a key containing keys[0] (else keys[1], ...) must equal `want`."""
    def check(c):
        items = [(k.lower(), v) for k, v in flat_items(c.res) if isinstance(v, bool) and "trunc" not in k.lower()]
        for s in keys:
            vals = [v for k, v in items if s in k]
            if vals:
                return all(v == want for v in vals)
        return False
    return check


def ranked(scores: dict, k: int, ignore=(), extra=None):
    """Check that some id list starts with the reference top-k (in non-increasing score order).
    k is shrunk until there is no tie at the cut, so ties cannot cause a false failure."""
    items = sorted(((n, s) for n, s in scores.items() if n not in ignore), key=lambda x: -x[1])
    while 0 < k < len(items) and abs(items[k - 1][1] - items[k][1]) < 1e-9:
        k -= 1
    if k == 0:
        return None
    want, sc = {n for n, _ in items[:k]}, dict(items)

    def check(c):
        lists = list(id_lists(c.res)) + (list(extra(c.res)) if extra else [])
        for l in lists:
            l = [i for i in l if i not in ignore]
            if len(l) >= k and set(l[:k]) == want:
                v = [sc[i] for i in l[:k]]
                if all(v[i] >= v[i + 1] - 1e-9 for i in range(k - 1)):
                    return True
        return False
    return check


def partner_lists(res, me: str):
    """For pair-style results ([{source: ref, target: ref, score}, ...]): the node paired with `me`, in order."""
    for x in walk(res):
        if isinstance(x, list) and x and all(isinstance(e, dict) for e in x):
            partners = []
            for e in x:
                ids = [v["id"] for v in e.values() if isinstance(v, dict) and "id" in v]
                ids += [i for v in e.values() if isinstance(v, list) for i in
                        [w["id"] for w in v if isinstance(w, dict) and "id" in w]]
                ids = [i for i in ids if i != me]
                if len(ids) == 1:
                    partners.append(ids[0])
            if len(partners) == len(x):
                yield partners


def path_ok(G, path, s, t, length=None, weight=None) -> bool:
    if not path or path[0] != s or path[-1] != t:
        return False
    total = 0.0
    for u, v in zip(path, path[1:]):
        if not G.has_edge(u, v):
            return False
        total += G[u][v].get(weight, 1) if weight else 1
    return length is None or abs(total - length) <= 1e-3 * max(1.0, length)


def all_of(*checks):
    checks = [c for c in checks if c is not None]
    return lambda c: all(f(c) for f in checks)


# ------------------------------------------------------------------ test cases
@dataclass
class Case:
    graph: str
    params: dict                     # semantic parameters; see ROLES below
    check: Callable | None           # None: no reference, only "runs and returns ok"
    name: str = ""
    essential: bool = False          # a tool that cannot even express this call fails the case (else: not applicable)


class Alt(list):
    """Several acceptable values for a parameter; the first one the tool's enum allows is used."""


_NX: dict[str, nx.Graph] = {}


def NX(gid: str):
    if gid not in _NX:
        _NX[gid] = to_networkx(GraphStore().get(gid))
    return _NX[gid]


def nodes_of(gid):
    return sorted(NX(gid).nodes())


WEIGHT_MODES = ((False, "unweighted"), (True, "weighted"))   # both are tested, neither is preferred


def cases_for(name: str) -> list[Case]:
    K, L, C, P, A = (NX(g) for g in ("karate", "lesmis", "courses", "projects", "airports"))
    ln = nodes_of("lesmis")
    out: list[Case] = []
    add = lambda g, p, f, n="", ess=False: out.append(Case(g, p, f, n, ess))

    if name == "graph_summary":
        for gid in ("karate", "courses", "airports"):
            G = NX(gid)
            add(gid, {}, lambda c, G=G: has_num(c.res, G.number_of_nodes()) and has_num(c.res, G.number_of_edges()), gid)
    elif name == "degree_centrality":
        add("karate", {"top_k": 5}, ranked(dict(K.degree()), 5), "karate total")
        add("airports", {"top_k": 5, "direction": Alt(["out"])}, ranked(dict(A.out_degree()), 5), "airports out")
        add("airports", {"top_k": 5, "direction": Alt(["in"])}, ranked(dict(A.in_degree()), 5), "airports in")
    elif name == "degree_distribution":
        for gid in ("karate", "courses"):
            G = NX(gid)
            hist = nx.degree_histogram(G)
            add(gid, {}, lambda c, G=G, hist=hist: has_num(c.res, max(d for _, d in G.degree()))
                or any(x == hist for x in walk(c.res)), f"{gid} degree histogram / max degree")
    elif name == "k_hop_neighborhood":
        ball = set(nx.single_source_shortest_path_length(K, "m1", cutoff=2))
        add("karate", {"node": "m1", "k": 2},
            lambda c: sub_nodes(c) in (ball, ball - {"m1"}) and (has_num(c.res, len(ball) - 1) or has_num(c.res, len(ball))),
            "karate m1 k=2")
        anc = nx.ancestors(C, "CS305")
        add("courses", {"node": "CS305", "k": 10, "direction": Alt(["in"])},
            lambda c: sub_nodes(c) in (anc, anc | {"CS305"}), "courses ancestors of CS305", ess=True)
    elif name == "ego_network":
        n1 = set(K["m1"])
        add("karate", {"node": "m1", "radius": 1}, lambda c: sub_nodes(c) in (n1 | {"m1"}, n1), "karate m1 r=1")
        n2 = set(nx.single_source_shortest_path_length(K, "m34", cutoff=2))
        add("karate", {"node": "m34", "radius": 2}, lambda c: sub_nodes(c) in (n2, n2 - {"m34"}), "karate m34 r=2", ess=True)
    elif name == "reachability":
        add("courses", {"source": "CS101", "target": "CS302"}, bool_is(("reach", "path", "exist"), True), "yes")
        add("courses", {"source": "CS302", "target": "CS101"}, bool_is(("reach", "path", "exist"), False), "no (wrong way)")
        add("karate", {"source": "m1", "target": "m34"}, bool_is(("reach", "path", "exist"), True), "karate yes")
    elif name == "shortest_path_unweighted":
        for gid, s, t in (("karate", "m1", "m34"), ("airports", "MAA", "LIS")):
            G = NX(gid)
            d = nx.shortest_path_length(G, s, t)

            def chk(c, G=G, s=s, t=t, d=d):
                paths = [l for l in id_lists(c.res) if l and l[0] == s and l[-1] == t]
                good = [p for p in paths if path_ok(G, p, s, t, d)]
                return (has_num(c.res, d) or bool(good)) and len(good) == len(paths)
            add(gid, {"source": s, "target": t}, chk, f"{gid} {s}->{t}")
    elif name == "connected_components":
        for gid in ("projects", "karate"):
            G = NX(gid)
            comps = list(nx.connected_components(G))
            add(gid, {}, lambda c, comps=comps: has_num(c.res, len(comps)) and has_num(c.res, max(map(len, comps))), gid)
    elif name == "clustering_coefficient":
        add("karate", {"node": "m1"}, lambda c: has_num(c.res, nx.clustering(K, "m1"), 5e-3), "karate m1")
        add("lesmis", {"node": ln[10]}, lambda c: has_num(c.res, nx.clustering(L, ln[10]), 5e-3), "lesmis node")
    elif name == "node_similarity":
        add("karate", {"node": "m1", "other": "m2"}, None, "sanity m1,m2")
        add("karate", {"node": "m34"}, None, "sanity m34")
    elif name == "shortest_path_weighted":
        for gid, s, t in (("airports", "MAA", "LIS"), ("lesmis", ln[3], ln[-5])):
            G = NX(gid)
            d = nx.dijkstra_path_length(G, s, t, weight="weight")

            def chk(c, G=G, s=s, t=t, d=d):
                paths = [l for l in id_lists(c.res) if l and l[0] == s and l[-1] == t]
                good = [p for p in paths if path_ok(G, p, s, t, d, "weight")]
                return (has_num(c.res, d) or bool(good)) and len(good) == len(paths)
            add(gid, {"source": s, "target": t}, chk, f"{gid} {s}->{t}")
    elif name == "pagerank":
        add("karate", {"top_k": 5, "alpha": 0.85}, all_of(ranked(nx.pagerank(K, alpha=0.85), 5),
            lambda c: has_num(c.res, max(nx.pagerank(K, alpha=0.85).values()), 2e-2)), "karate")
        pr = nx.pagerank(C, alpha=0.85)
        add("courses", {"top_k": 3, "alpha": 0.85}, ranked(pr, 3), "courses (dangling nodes)")
        # airports weights are km: weighted and unweighted rankings differ (5th place DXB vs IST)
        for w, label in WEIGHT_MODES:
            ref = nx.pagerank(A, alpha=0.85, weight="weight" if w else None)
            add("airports", {"top_k": 5, "alpha": 0.85, "weighted": w}, ranked(ref, 5), f"airports {label}")
    elif name == "personalized_pagerank":
        for seed in ("m1", "m34"):
            pr = nx.pagerank(K, alpha=0.85, personalization={seed: 1})
            add("karate", {"node": seed, "alpha": 0.85, "top_k": 6}, ranked(pr, 5, ignore={seed}), f"karate seed {seed}")
        for w, label in WEIGHT_MODES:
            ref = nx.pagerank(A, alpha=0.85, personalization={"MAA": 1}, weight="weight" if w else None)
            add("airports", {"node": "MAA", "alpha": 0.85, "top_k": 6, "weighted": w},
                ranked(ref, 5, ignore={"MAA"}), f"airports seed MAA {label}")
    elif name == "hits":
        h, a = nx.hits(K, max_iter=1000, tol=1e-10)
        add("karate", {"top_k": 5}, ranked(a, 5), "karate")
        add("lesmis", {"top_k": 5}, None, "lesmis sanity")
    elif name == "closeness_centrality":
        add("karate", {"top_k": 5}, ranked(nx.closeness_centrality(K), 5), "karate")
        add("karate", {"node": "m1"}, lambda c: has_num(c.res, nx.closeness_centrality(K)["m1"], 5e-3), "karate m1")
    elif name == "strongly_connected_components":
        sccs = list(nx.strongly_connected_components(C))
        add("courses", {}, lambda c: has_num(c.res, len(sccs)), "DAG: one SCC per course")
        sa = list(nx.strongly_connected_components(A))
        add("airports", {}, lambda c: has_num(c.res, len(sa)) and has_num(c.res, max(map(len, sa))), "airports")
    elif name == "topological_sort":
        def topo(c):
            for l in id_lists(c.res):
                if len(l) == C.number_of_nodes():
                    pos = {n: i for i, n in enumerate(l)}
                    if set(pos) == set(C) and all(pos[u] < pos[v] for u, v in C.edges()):
                        return True
            return False
        add("courses", {}, topo, "valid order")
    elif name == "minimum_spanning_tree":
        def edge_total(c):
            es = [x for x in walk(c.res) if isinstance(x, dict) and "source" in x and "target" in x]
            return sum(e.get("weight", 1) for e in es)
        wl = sum(d["weight"] for _, _, d in nx.minimum_spanning_edges(L, data=True))
        add("lesmis", {}, lambda c: has_num(c.res, wl, 1e-4) or abs(edge_total(c) - wl) < 1e-6, "lesmis total weight")
        add("karate", {}, lambda c: has_num(c.res, 33) or abs(edge_total(c) - 33) < 1e-6, "karate 33 edges")
        # Directed graph: a spanning tree ignores direction (a pair joined both ways keeps the smaller weight).
        # This is what an MST question about airports means (q16), so a tool that refuses directed graphs fails.
        U = nx.Graph()
        for u, v, d in A.edges(data=True):
            if not U.has_edge(u, v) or d["weight"] < U[u][v]["weight"]:
                U.add_edge(u, v, weight=d["weight"])
        wa = sum(d["weight"] for _, _, d in nx.minimum_spanning_edges(U, data=True))
        add("airports", {}, lambda c: has_num(c.res, wa, 1e-4) or abs(edge_total(c) - wa) < 1e-3,
            "airports (directed: directions ignored)")
    elif name == "diameter_eccentricity":
        add("karate", {}, lambda c: has_num(c.res, nx.diameter(K)), "karate diameter")
        add("karate", {}, lambda c: has_num(c.res, nx.radius(K)) or has_set(c.res, nx.center(K)), "karate radius or centre")
        add("lesmis", {"node": ln[10]}, lambda c: has_num(c.res, nx.eccentricity(L, ln[10])), "lesmis eccentricity of one node")
    elif name == "bipartite_check":
        add("projects", {}, bool_is(("bipartite",), True), "projects yes")
        add("karate", {}, bool_is(("bipartite",), False), "karate no")
    elif name == "articulation_points_bridges":
        for gid in ("karate", "lesmis"):
            G = NX(gid).to_undirected()
            aps, br = set(nx.articulation_points(G)), list(nx.bridges(G))
            add(gid, {}, lambda c, aps=aps, br=br: (has_set(c.res, aps) or (len(aps) > 10 and has_num(c.res, len(aps))))
                and has_num(c.res, len(br)), gid)
    elif name == "k_core":
        for gid, k in (("karate", 4), ("lesmis", 5)):
            core = set(nx.k_core(NX(gid), k).nodes)
            add(gid, {"k": k}, lambda c, core=core: sub_nodes(c) == core or has_set(c.res, core), f"{gid} k={k}")
    elif name == "label_propagation":
        add("karate", {}, None, "sanity karate")
        add("lesmis", {}, None, "sanity lesmis")
    elif name == "link_prediction":
        cn = {v: len(list(nx.common_neighbors(K, "m1", v))) for v in K if v != "m1" and not K.has_edge("m1", v)}
        rk = ranked(cn, 5, extra=lambda res: partner_lists(res, "m1"))
        add("karate", {"node": "m1", "top_k": 5, "method": Alt(["common_neighbors", "common_neighbours", "cn"])},
            lambda c: True if rk is None else rk(c), "karate m1 common neighbours")
    elif name == "greedy_coloring":
        def coloring(c):
            col = {}
            for x in walk(c.res):
                if isinstance(x, dict) and "id" in x:
                    for k, v in x.items():
                        if "color" in k.lower() and isinstance(v, int):
                            col[x["id"]] = v
            if not col:
                return any(5 <= n <= 10 for n in numbers(c.res))
            return all(col[u] != col[v] for u, v in K.edges() if u in col and v in col)
        add("karate", {"top_k": 100}, coloring, "proper colouring")
    elif name == "betweenness_centrality":
        b = nx.betweenness_centrality(K, normalized=True)
        raw = nx.betweenness_centrality(K, normalized=False)
        top = max(b, key=b.get)
        add("karate", {"top_k": 5}, all_of(ranked(b, 5), lambda c: has_num(c.res, b[top], 2e-2) or has_num(c.res, raw[top], 2e-2)), "karate")
        add("courses", {"top_k": 3}, ranked(nx.betweenness_centrality(C), 3), "courses (directed)")
    elif name == "louvain":
        add("karate", {"seed": 1}, lambda c: any(0.37 <= x <= 0.4199 for x in numbers(c.res)), "karate modularity in range")
        add("lesmis", {"seed": 1}, lambda c: any(0.5 <= x <= 0.57 for x in numbers(c.res)), "lesmis modularity in range")
    elif name == "girvan_newman":
        splits = list(nx.algorithms.community.girvan_newman(K))
        best = max(splits[:8], key=lambda p: nx.algorithms.community.modularity(K, p))
        ok_sizes = lambda c: any(all(has_num(c.res, len(s)) for s in part) for part in (splits[0], best))
        add("karate", {}, ok_sizes, "karate: first split or best-modularity split")
    elif name == "max_flow_min_cut":
        H = K.to_directed()
        nx.set_edge_attributes(H, 1, "capacity")
        f1 = nx.maximum_flow_value(H, "m1", "m34")
        add("karate", {"source": "m1", "sink": "m34"}, lambda c: has_num(c.res, f1), "karate unit capacity")
        HA = nx.DiGraph((u, v, {"capacity": d["airlines"]}) for u, v, d in A.edges(data=True))
        f2 = nx.maximum_flow_value(HA, "MAA", "LIS")
        add("airports", {"source": "MAA", "sink": "LIS", "capacity": "airlines"}, lambda c: has_num(c.res, f2), "airports by airlines", ess=True)
    elif name == "bipartite_matching":
        students = {n for n, d in P.nodes(data=True) if d.get("side") == "student"}
        m = len(nx.bipartite.hopcroft_karp_matching(P, top_nodes=students)) // 2
        add("projects", {"side_attribute": "side", "left_value": "student"}, lambda c: has_num(c.res, m), "projects matching size")
    elif name == "maximal_cliques":
        cl = list(nx.find_cliques(K))
        big = max(map(len, cl))
        def largest_ok(c):
            return has_num(c.res, big) and any(len(l) == big and all(K.has_edge(a, b) for a in l for b in l if a != b)
                                              for l in id_lists(c.res))
        add("karate", {}, largest_ok, "karate largest clique is a clique")
        add("karate", {}, lambda c: has_num(c.res, len(cl)), "karate total number of maximal cliques")
    elif name == "motif_count":
        add("karate", {"motif": Alt(["triangle", "triangles", "closed_triangle"])},
            lambda c: has_num(c.res, sum(nx.triangles(K).values()) // 3), "karate triangles")
        add("lesmis", {"motif": Alt(["triangle", "triangles", "closed_triangle"])},
            lambda c: has_num(c.res, sum(nx.triangles(L).values()) // 3), "lesmis triangles")
    elif name == "node_embedding_similarity":
        nb = set(K["m1"])
        add("karate", {"node": "m1", "top_k": 5, "seed": 7},
            lambda c: any(set(l[:5]) & nb for l in id_lists(c.res)), "a neighbour of m1 in top 5")
    return out


# ------------------------------------------------------------------ adapting semantic params to a manifest
ROLES = {
    "source": ["source", "src", "source_node", "start", "from_node", "origin"],
    "target": ["target", "dest", "destination", "sink", "target_node", "end", "to_node"],
    "sink": ["sink", "target", "dest", "destination", "target_node"],
    "node": ["node", "node_id", "node1", "node_a", "seed_node", "seeds", "seed_nodes", "source_node", "ego", "center"],
    "other": ["other", "node2", "node_b", "other_node", "target_node", "target"],
    "top_k": ["top_k"], "k": ["k"],
    "direction": ["direction", "mode", "degree_type"],
    "alpha": ["alpha", "damping"],
    "radius": ["radius", "level", "hops", "k"],
    "capacity": ["capacity", "capacity_attribute", "capacity_attr"],
    "method": ["method", "metric", "measure"],
    "motif": ["motif", "motif_type", "size"],
    "side_attribute": ["side_attribute", "side_attr"],
    "left_value": ["left_value", "left_side", "left_label"],
    "seed": ["seed", "random_seed"],
    "weighted": ["weighted", "use_weights", "use_weight", "use_edge_weights"],
}


# Knobs that may be left at the tool's default. "weighted" is soft on purpose: a tool with no weight
# switch is called as it is, and the NetworkX reference decides whether its fixed mode was right.
SOFT = {"top_k", "seed", "alpha", "motif", "weighted"}


def adapt(manifest: dict, params: dict) -> tuple[dict | None, str]:
    props = manifest["parameters"]["properties"]
    required = [r for r in manifest["parameters"].get("required", []) if r != "graph_id"]
    kwargs, used = {}, set()
    for role, value in params.items():
        prop = next((p for p in ROLES.get(role, [role]) if p in props and p not in used), None)
        if prop is None:
            if role in SOFT and role not in required:
                continue
            return None, f"no parameter for '{role}'"
        spec = props[prop]
        if isinstance(value, Alt):
            choices = [v for v in value if "enum" not in spec or v in spec["enum"]]
            if not choices:
                return None, f"'{prop}' does not accept any of {list(value)}"
            value = choices[0]
        elif "enum" in spec and value not in spec["enum"]:
            return None, f"'{prop}' does not accept {value!r}"
        if spec.get("type") == "array" and not isinstance(value, list):
            value = [value]
        kwargs[prop], _ = value, used.add(prop)
    missing = [r for r in required if r not in kwargs and "default" not in props[r]]
    if missing:
        return None, f"required parameter(s) not covered by the test: {missing}"
    return kwargs, ""


# ------------------------------------------------------------------ running
@dataclass
class Ctx:
    res: object
    out: dict
    store: GraphStore
    G: object


class _Timeout(Exception):
    pass


def call_with_timeout(fn, seconds):
    if not hasattr(signal, "SIGALRM"):          # Windows: no hard timeout, elapsed time is checked afterwards
        return fn()
    def handler(*_):
        raise _Timeout()
    old = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def run_case(tool, case: Case) -> dict:
    kwargs, why = adapt(tool.manifest, case.params)
    if kwargs is None:
        inexpressible = case.essential and (why.startswith("no parameter") or "does not accept" in why)
        return {"case": case.name, "outcome": "fail" if inexpressible else "na",
                "detail": f"tool cannot express this call: {why}" if inexpressible else why}
    store = GraphStore()
    t0 = time.perf_counter()
    try:
        out = call_with_timeout(lambda: tool.run(store, graph_id=case.graph, **kwargs), TIME_LIMIT_SECONDS)
    except _Timeout:
        return {"case": case.name, "outcome": "fail", "detail": f"timeout > {TIME_LIMIT_SECONDS}s"}
    except Exception as exc:
        return {"case": case.name, "outcome": "fail", "detail": f"crash {type(exc).__name__}: {str(exc)[:80]}"}
    secs = time.perf_counter() - t0
    rec = {"case": case.name, "secs": round(secs, 3), "args": kwargs}
    if not isinstance(out, dict) or out.get("status") != "ok":
        err = out.get("error") if isinstance(out, dict) else out
        return {**rec, "outcome": "fail", "detail": f"returned error: {str(err)[:100]}"}
    size = len(json.dumps(out, default=str).encode())
    rec["bytes"], rec["fingerprint"] = size, fingerprint(out["result"])
    if size > MAX_OUTPUT_BYTES or secs > TIME_LIMIT_SECONDS:
        return {**rec, "outcome": "fail", "detail": f"output {size} B / {secs:.1f}s over the contract limit"}
    if case.check is None:
        return {**rec, "outcome": "pass", "detail": "sanity only"}
    try:
        good = bool(case.check(Ctx(with_summary_numbers(out), out, store, NX(case.graph))))
    except Exception as exc:
        return {**rec, "outcome": "fail", "detail": f"check crashed: {type(exc).__name__}: {exc}"}
    detail = ""
    if not good:
        detail = "output disagrees with NetworkX reference"
        if "weighted" in case.params and not any(p in tool.manifest["parameters"]["properties"]
                                                 for p in ROLES["weighted"]):
            detail += " (tool has no weight switch, so it cannot run in this mode)"
    return {**rec, "outcome": "pass" if good else "fail", "detail": detail}


def with_summary_numbers(out: dict):
    """The agent reads `summary` as well as `result`, so numbers stated only in the summary count as output."""
    nums = [float(x) for x in re.findall(r"(?<![\w.])-?\d[\d,]*\.?\d*", str(out.get("summary", "")).replace(",", ""))
            if x not in ("", "-")]
    return {"result": out["result"], "summary_numbers": nums}


def fingerprint(res) -> list[str]:
    """First five ids of the first id list: used for agreement between implementations."""
    for l in id_lists(res):
        return sorted(l[:5])
    return []


@dataclass
class Impl:
    folder: Path
    implementation_id: str = ""
    valid: bool = True
    problems: list[str] = field(default_factory=list)
    cases: list[dict] = field(default_factory=list)
    deterministic: bool = True
    applicable: int = 0
    score: float = 0.0
    consensus: float = 0.0


def evaluate(folder: Path, cases: list[Case]) -> Impl:
    impl = Impl(folder)
    rep = validate(folder)
    if rep.errors:
        impl.valid, impl.problems = False, rep.errors[:3]
        return impl
    try:
        tool = load_tool(folder)
    except Exception as exc:
        impl.valid, impl.problems = False, [f"load: {exc}"]
        return impl
    impl.implementation_id = tool.manifest.get("implementation_id", folder.name)
    impl.cases = [run_case(tool, c) for c in cases]
    if cases:                                     # determinism: same call twice must give the same answer
        a, b = run_case(tool, cases[0]), run_case(tool, cases[0])
        impl.deterministic = a.get("fingerprint") == b.get("fingerprint") and a["outcome"] == b["outcome"]
    applicable = [r for r in impl.cases if r["outcome"] != "na"]
    impl.applicable = len(applicable)
    impl.score = sum(r["outcome"] == "pass" for r in applicable) / len(applicable) if applicable else 0.0
    return impl


def rank(impls: list[Impl]) -> list[Impl]:
    def key(i: Impl):
        times = [r["secs"] for r in i.cases if "secs" in r] or [99.0]
        sizes = [r["bytes"] for r in i.cases if "bytes" in r] or [10**9]
        return (not i.valid, -i.score, -i.applicable, not i.deterministic, -i.consensus, int(min(statistics.median(times), 10.0)),
                statistics.median(sizes), i.implementation_id or i.folder.name)
    return sorted(impls, key=key)


def apply_consensus(impls: list[Impl]) -> None:
    """For each case, the share of the other implementations whose top-5 ids agree with this one."""
    live = [i for i in impls if i.valid and i.cases]
    for idx in range(len(live[0].cases) if live else 0):
        prints = [tuple(i.cases[idx].get("fingerprint") or ()) for i in live]
        for i, p in zip(live, prints):
            if len(live) > 1 and p:
                i.consensus += sum(q == p for q in prints) / len(live) / max(1, len(i.cases))


def install(selected: dict, dest: Path, partial: bool) -> None:
    """Copy the winners into dest. A partial run (--only) replaces just those tools' folders and
    leaves every other installed tool alone; a full run rebuilds dest from scratch."""
    if not partial and dest.exists():
        shutil.rmtree(dest)
    for name, s in selected.items():
        if (dest / name).exists():
            shutil.rmtree(dest / name)
        shutil.copytree(s["folder"], dest / name / Path(s["folder"]).name)


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="registry_all/tools", help="folder with <tool_name>/<implementation>/ (the full class registry)")
    ap.add_argument("--out", default="selected_tools.json")
    ap.add_argument("--report", default="selection_report.json")
    ap.add_argument("--install", nargs="?", const="registry/tools", metavar="DIR",
                    help="copy the winning implementations into DIR (default registry/tools); with --only, "
                         "only those tools are replaced")
    ap.add_argument("--only", nargs="*", help="test only these tool names")
    args = ap.parse_args()

    source = Path(args.source)
    if not source.is_dir():
        sys.exit(f"--source {source} is not a folder (put the class registry's tools/ folder there)")
    names = sorted(p.name for p in source.iterdir() if p.is_dir() and (not args.only or p.name in args.only))

    selected, report = {}, {}
    for name in names:
        cases = cases_for(name)
        folders = sorted(p for p in (source / name).iterdir() if (p / "tool.json").is_file())
        impls = [evaluate(f, cases) for f in folders]
        apply_consensus(impls)
        ordered = rank(impls)
        best = ordered[0]
        print(f"\n{name}  ({len(folders)} implementations, {len(cases)} test cases)")
        for i in ordered:
            tag = "FAIL validator" if not i.valid else f"score {i.score:.2f}  agree {i.consensus:.2f}" + ("" if i.deterministic else "  NON-DETERMINISTIC")
            failed = [r["case"] for r in i.cases if r["outcome"] == "fail"]
            mark = "->" if i is best else "  "
            print(f"  {mark} {i.folder.name:10} {tag}" + (f"   failed: {', '.join(failed)}" if failed else ""))
        if not best.valid:
            print("  !! no usable implementation; the agent will have no", name)
            report[name] = [{"folder": i.folder.name, "valid": False, "problems": i.problems} for i in ordered]
            continue
        selected[name] = {
            "implementation_id": best.implementation_id, "folder": str(best.folder), "score": round(best.score, 3),
            "cases_passed": sum(r["outcome"] == "pass" for r in best.cases), "cases_total": len(cases),
            "cases_applicable": best.applicable,
            "runners_up": [i.implementation_id for i in ordered[1:3] if i.valid],
        }
        report[name] = [{"folder": i.folder.name, "implementation_id": i.implementation_id, "valid": i.valid,
                         "problems": i.problems, "score": round(i.score, 3), "agreement": round(i.consensus, 3),
                         "deterministic": i.deterministic, "applicable_cases": i.applicable,
                         "cases": [{k: v for k, v in r.items() if k not in ("fingerprint", "args")} for r in i.cases]}
                        for i in ordered]

    Path(args.out).write_text(json.dumps(selected, indent=2), encoding="utf-8")
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    perfect = sum(1 for s in selected.values() if s["cases_passed"] == s["cases_applicable"])
    print(f"\nSelected {len(selected)}/{len(names)} tools ({perfect} pass every case they could be tested on). "
          f"Wrote {args.out}, {args.report}.")

    if args.install:
        dest = Path(args.install)
        install(selected, dest, partial=bool(args.only))
        what = "replaced " + ", ".join(selected) if args.only else f"installed {len(selected)} winners"
        print(f"{dest}/: {what} (one implementation per tool).")
    return 0


if __name__ == "__main__":
    sys.exit(main())