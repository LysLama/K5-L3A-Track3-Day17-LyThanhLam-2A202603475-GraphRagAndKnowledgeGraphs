"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g or graph()
    q_norm = re.sub(r"\s+", " ", question.lower())
    candidates: list[tuple[int, str, str]] = []
    for n, d in g.nodes(data=True):
        if d.get("type") in ("Page", "Section", "Object"):
            continue
        lbl = canon(d.get("label", ""))
        if not lbl:
            continue
        is_single = (" " not in lbl) and ("." not in lbl)
        if is_single and len(lbl) < 4:
            continue
        candidates.append((len(lbl), lbl, n))
    candidates.sort(key=lambda x: (-x[0], x[2]))

    out: list[str] = []
    for _, lbl, n in candidates:
        if re.search(rf"(?<![a-z0-9.]){re.escape(lbl)}(?![a-z0-9.])", q_norm):
            out.append(n)

    page_seeds: list[str] = []
    for chunk in get_retriever().search(question, max(k_pages * 3, 6)):
        pid = f"page:{chunk['slug']}"
        if pid in g and pid not in page_seeds:
            page_seeds.append(pid)
            if len(page_seeds) >= k_pages:
                break
    out.extend(page_seeds)
    return list(dict.fromkeys(out))


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    start_set = {n for n in start if n in g}
    visited: set[str] = set(start_set)
    edges_out: list[tuple] = []
    seen_edges: set[tuple] = set()
    queue = deque((n, 0) for n in start if n in g)

    while queue:
        n, depth = queue.popleft()
        if depth >= hops:
            continue
        if n not in start_set and g.degree(n) > HUB_DEGREE:
            continue
        incident = list(g.out_edges(n, keys=True, data=True)) + list(g.in_edges(n, keys=True, data=True))
        for u, v, key, d in incident:
            if d.get("relation") in SKIP_RELATIONS:
                continue
            ekey = (u, v, key)
            if ekey not in seen_edges:
                seen_edges.add(ekey)
                edges_out.append((u, v, d))
            nxt = v if u == n else u
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, depth + 1))

    return visited, edges_out


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    * Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    * Passages: for the reached pages (page:<slug> nodes), rank them by how many kept facts
      cite them, keep MAX_PAGES, and add the best BM25 chunk *from that page* for the question.
      Format passages as "[slug] text" so generate() can cite them.
    """
    q_tokens = set(tokenize(question))
    eligible = [
        (u, v, d) for u, v, d in edges
        if d.get("layer") == "llm" or d.get("relation") in ("RELATED", "LINKS_TO", "MENTIONS")
    ]
    eligible.sort(
        key=lambda e: (_edge_score(e[2], q_tokens, g, e[0], e[1]), e[2].get("weight", 0)),
        reverse=True,
    )
    kept = eligible[:MAX_FACTS]

    fact_lines: list[str] = []
    cite_counts: dict[str, int] = {}
    reached_pages = {n.removeprefix("page:") for n in nodes if n.startswith("page:")}
    for u, v, d in kept:
        src = d.get("source", "")
        ev = d.get("evidence", "")
        if d.get("layer") == "llm" and ev:
            fact_lines.append(f'{_label(g, u)} -[{d["relation"]}]-> {_label(g, v)}   [{src}] "{ev}"')
        else:
            fact_lines.append(f'{_label(g, u)} -[{d["relation"]}]-> {_label(g, v)}   [{src}]')
        if src and f"page:{src}" in g:
            cite_counts[src] = cite_counts.get(src, 0) + (2 if d.get("layer") == "llm" else 1)
            reached_pages.add(src)
        for endpoint in (u, v):
            if endpoint.startswith("page:"):
                slug = endpoint.removeprefix("page:")
                cite_counts[slug] = cite_counts.get(slug, 0) + 1

    ret = get_retriever()
    q_list = tokenize(question)
    chunk_scores = ret.bm25.scores(q_list)
    best_chunk_by_slug: dict[str, tuple[float, dict]] = {}
    for chunk, sc in zip(ret.chunks, chunk_scores):
        slug = chunk["slug"]
        if slug not in reached_pages:
            continue
        prev = best_chunk_by_slug.get(slug)
        if prev is None or sc > prev[0]:
            best_chunk_by_slug[slug] = (sc, chunk)

    ranked_pages = sorted(
        (s for s in reached_pages if s in best_chunk_by_slug),
        key=lambda s: (cite_counts.get(s, 0), best_chunk_by_slug[s][0]),
        reverse=True,
    )[:MAX_PAGES]

    passages = [f"[{s}] {best_chunk_by_slug[s][1]['text']}" for s in ranked_pages]
    parts: list[str] = []
    if fact_lines:
        parts.append("Knowledge graph facts:\n" + "\n".join(fact_lines))
    if passages:
        parts.append("Supporting passages:\n" + "\n\n".join(passages))
    return "\n\n".join(parts), ranked_pages


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
