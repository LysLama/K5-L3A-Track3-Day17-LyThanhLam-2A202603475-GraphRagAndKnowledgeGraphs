"""Bonus (+5) — Global GraphRAG using Louvain community summaries and Map-Reduce search.

Reference: Edge et al., "From Local to Global: A Graph RAG Approach to Query-Focused Summarization"
(arXiv:2404.16130).

    python -m kb.global_rag --build             # detect Louvain communities and summarize them
    python -m kb.global_rag --eval-aggregation  # evaluate on aggregation questions in questions.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter

import networkx as nx

from . import config, llm
from .benchmark import judge as bench_judge, load_questions, page_recall
from .crawl import load_pages
from .flat_rag import generate
from .graph_build import load as load_graph
from .graph_rag import SKIP_RELATIONS

COMMUNITIES_FILE = config.OUT / "community_summaries.json"

SUMMARY_SYSTEM = """You summarize one community from a knowledge graph of the Graph Nexus JavaScript SDK.
Using ONLY the provided nodes, facts, and page excerpts, write a concise, information-dense summary
(at most 180 words) covering:
- The main theme/subsystem of this community
- Specific API methods, options, behaviors, lists, and limitations (keep exact lists and names!)
- Source page slugs in square brackets, e.g. [graph-nexus-features-graph-centrality].
Do not invent facts outside the provided context."""

MAP_SYSTEM = """You perform the Map step of GraphRAG Global Search on a batch of community summaries.
Given a user question and community summaries, extract every concrete fact relevant to answering
the question and assign an importance score from 0 to 100 (0 = irrelevant, 100 = directly answers).
Reply with one JSON object and nothing else:
{"score": <int 0-100>, "points": ["<concrete fact with [slug] citation>", ...]}"""


def _undirected_projection(g: nx.MultiDiGraph) -> nx.Graph:
    """Project the semantic/entity/page graph into an undirected weighted graph for Louvain."""
    ug = nx.Graph()
    for n, d in g.nodes(data=True):
        if d.get("type") in ("Section", "Object"):
            continue
        ug.add_node(n, **d)
    for u, v, d in g.edges(data=True):
        if u not in ug or v not in ug or u == v:
            continue
        if d.get("relation") in SKIP_RELATIONS:
            continue
        w = 3.0 if d.get("layer") == "llm" else float(d.get("weight", 1.0))
        if ug.has_edge(u, v):
            ug[u][v]["weight"] += w
        else:
            ug.add_edge(u, v, weight=w)
    return ug


def detect_communities(g: nx.MultiDiGraph, resolution: float = 1.0, seed: int = 42) -> list[set[str]]:
    """Run Louvain community detection and keep non-trivial communities (>= 2 nodes)."""
    ug = _undirected_projection(g)
    comms = nx.community.louvain_communities(ug, weight="weight", resolution=resolution, seed=seed)
    return sorted([c for c in comms if len(c) >= 2], key=lambda c: (-len(c), sorted(c)[0]))


def _summarize_one(args: tuple[int, set[str], nx.MultiDiGraph, dict[str, dict]]) -> dict:
    cid, nodes, g, page_map = args
    facts: list[str] = []
    slugs: set[str] = set()
    for n in sorted(nodes):
        if n.startswith("page:"):
            slugs.add(n.removeprefix("page:"))
    for u, v, d in g.edges(data=True):
        if u in nodes and v in nodes and d.get("layer") == "llm":
            src = d.get("source", "")
            if src:
                slugs.add(src)
            ul = g.nodes[u].get("label", u)
            vl = g.nodes[v].get("label", v)
            facts.append(f'{ul} -[{d["relation"]}]-> {vl} [{src}] "{d.get("evidence", "")}"')

    # Include compact excerpts from member pages so list/aggregation details (e.g. unsupported languages,
    # centrality measures) are preserved in community summaries.
    excerpts: list[str] = []
    for slug in sorted(slugs)[:8]:
        p = page_map.get(slug)
        if p:
            excerpts.append(f"[{slug}] {p['title']}: {p['markdown'][:1400]}")

    node_labels = [g.nodes[n].get("label", n) for n in sorted(nodes) if not n.startswith("page:")][:30]
    prompt = (
        f"Community #{cid} ({len(nodes)} nodes, {len(slugs)} pages)\n"
        f"Key entities: {', '.join(node_labels)}\n\n"
        f"Graph facts:\n" + ("\n".join(facts[:35]) or "(none)") + "\n\n"
        f"Page excerpts:\n" + ("\n\n".join(excerpts) or "(none)")
    )
    summary = llm.chat(prompt, system=SUMMARY_SYSTEM, tier="fast", max_tokens=450).strip()
    return {
        "id": cid,
        "size": len(nodes),
        "pages": sorted(slugs),
        "summary": summary,
    }


def build_summaries(resolution: float = 1.0, seed: int = 42) -> tuple[list[dict], dict]:
    """Detect Louvain communities on out/graph.json and summarize each community."""
    g = load_graph()
    page_map = {p["slug"]: p for p in load_pages()}
    comms = detect_communities(g, resolution=resolution, seed=seed)
    llm.reset_usage()
    jobs = [(i, c, g, page_map) for i, c in enumerate(comms, 1)]
    summaries = llm.pmap(_summarize_one, jobs)
    u = llm.reset_usage()
    COMMUNITIES_FILE.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    stats = {
        "communities": len(summaries),
        "avg_size": round(sum(s["size"] for s in summaries) / max(1, len(summaries)), 1),
        "calls": u.calls,
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "llm_seconds": round(u.seconds, 1),
        "cost_usd": round(u.cost_usd(), 4),
    }
    return summaries, stats


def load_summaries() -> list[dict]:
    if not COMMUNITIES_FILE.exists():
        raise SystemExit("out/community_summaries.json missing: run `python -m kb.global_rag --build` first")
    return json.loads(COMMUNITIES_FILE.read_text(encoding="utf-8"))


def answer(question: str, batch_size: int = 4) -> dict:
    """Global Search (Map-Reduce over Louvain community summaries)."""
    summaries = load_summaries()
    batches = [summaries[i:i + batch_size] for i in range(0, len(summaries), batch_size)]

    def map_batch(batch: list[dict]) -> dict:
        text = "\n\n".join(
            f"### Community {c['id']} (pages: {', '.join(c['pages'])})\n{c['summary']}"
            for c in batch
        )
        prompt = f"Question: {question}\n\nCommunity summaries:\n{text}"
        raw = llm.chat(prompt, system=MAP_SYSTEM, tier="fast", max_tokens=400)
        parsed = llm.parse_json(raw, default={})
        if not isinstance(parsed, dict):
            parsed = {}
        try:
            score = int(parsed.get("score", 0))
        except (TypeError, ValueError):
            score = 0
        points = [str(p).strip() for p in (parsed.get("points") or []) if str(p).strip()]
        return {"score": score, "points": points, "pages": [p for c in batch for p in c["pages"]]}

    mapped = llm.pmap(map_batch, batches)
    kept = sorted([m for m in mapped if m["score"] > 0 and m["points"]], key=lambda x: -x["score"])
    context_lines = [f"(relevance {m['score']}) {pt}" for m in kept for pt in m["points"]]
    context = "\n".join(context_lines) or "(No relevant community summaries found.)"
    known = {p["slug"] for p in load_pages()}
    cited = list(dict.fromkeys(s for s in re.findall(r"\[([a-z0-9][a-z0-9-]*)\]", context) if s in known))
    ans = generate(question, context)
    return {
        "answer": ans,
        "pages": cited,
        "communities_used": len(kept),
        "total_communities": len(summaries),
        "context_tokens": llm.approx_tokens(context),
    }


def eval_aggregation() -> list[dict]:
    """Run Global Search on all `aggregation` questions in data/questions.json."""
    qs = [q for q in load_questions() if q["type"] == "aggregation"]
    results = []
    for q in qs:
        llm.reset_usage()
        out = answer(q["question"])
        u = llm.reset_usage()
        verdict = bench_judge(q, out["answer"])
        llm.reset_usage()
        results.append({
            "id": q["id"],
            "question": q["question"],
            "score": verdict["score"],
            "reason": verdict["reason"],
            "recall": page_recall(out["pages"], q["gold_pages"]),
            "pages": out["pages"],
            "communities_used": out["communities_used"],
            "calls": u.calls,
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,
            "cost_usd": round(u.cost_usd(), 5),
            "answer": out["answer"],
        })
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="build Louvain community summaries")
    ap.add_argument("--eval-aggregation", action="store_true", help="evaluate on aggregation questions")
    ap.add_argument("--ask", help="answer one question using Global Search")
    args = ap.parse_args()
    if args.build:
        _, stats = build_summaries()
        print(json.dumps(stats, indent=2))
    elif args.eval_aggregation:
        print(json.dumps(eval_aggregation(), indent=2, ensure_ascii=False))
    elif args.ask:
        print(json.dumps(answer(args.ask), indent=2, ensure_ascii=False))
    else:
        ap.print_help()
