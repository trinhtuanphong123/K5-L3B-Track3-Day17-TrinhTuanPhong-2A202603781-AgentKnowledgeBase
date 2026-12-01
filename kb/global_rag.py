"""Bonus — Global (community) summaries in the style of Microsoft GraphRAG (Edge et al., 2024,
arXiv:2404.16130), for questions that need *many* facts at once (`aggregation`).

    index   Louvain communities over the concept graph (llm-layer + RELATED edges), communities
            larger than MAX_COMMUNITY split again, then one LLM "community report" per community
            built from its typed facts and the notes of the pages those facts come from.
    query   map-reduce: BM25 picks the TOP_COMMUNITIES most relevant reports; each one is mapped
            (fast tier, in parallel) to rated points for the question; the best points are reduced
            by the shared generate() so the answer prompt is the same as every other system.

Deviation from the paper: the paper maps over *every* community report; with ~100 reports that
would be ~100 calls per question, so BM25 preselects the reports first.

    python -m kb.global_rag --build
    python -m kb.global_rag "Which centrality measures take link direction into account?"
    python -m kb.global_rag --hybrid "Name five languages the WebGL renderer does not support."
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from functools import lru_cache

import networkx as nx

from . import config, llm
from .crawl import load_pages
from .flat_rag import generate
from .graph_build import load
from .retriever import BM25, get_retriever, tokenize

COMMUNITIES_FILE = config.OUT / "communities.json"
NOTES_FILE = config.OUT / "page_notes.json"
SEED = 42                  # Louvain is randomised: fix the seed so the index is reproducible
MIN_COMMUNITY = 3          # smaller groups carry too little to be worth a report
MAX_COMMUNITY = 60         # bigger communities are split again (one extra level of hierarchy)
MAX_FACTS = 60             # facts per report prompt
MAX_NOTE_PAGES = 4         # pages whose notes are added to a report prompt
TOP_COMMUNITIES = 6        # reports mapped per question
MAX_POINTS = 20            # points kept for the reduce step
EXCLUDE = {"Section", "Object", "Symbol"}   # structural/API nodes; Page nodes stay as co-occurrence anchors
WEIGHTS = {"llm": 1.0, "RELATED": 0.5, "MENTIONED_IN": 0.3}

REPORT_SYSTEM = """You write a community report for a knowledge graph built from the Graph Nexus JavaScript SDK docs.
You get the typed facts of one community of related concepts, each with its source page slug, and notes
of the pages those facts come from. Write:
# <short title naming what the community is about>
<2-3 sentence summary>
- <finding: one concrete, self-contained fact> [source-slug]
(5-12 findings). Rules: only facts stated in the input; keep exact names, options and values; keep
every item of an enumeration (do not shorten lists); cite one source slug per finding; if sources
disagree, write a finding that starts with "CONFLICT:" and cites both."""

MAP_SYSTEM = """You help answer a question about the Graph Nexus JavaScript SDK from ONE community report.
Reply with JSON only: {"points": [{"text": "<fact relevant to the question, with its [slug] citation>", "score": <0-100>}]}
score = how much the point helps answer the question. Only use the report. If nothing in the report
is relevant, reply {"points": []}."""


# --------------------------------------------------------------------------- index
def concept_graph(g: nx.MultiDiGraph) -> nx.Graph:
    """Undirected weighted graph over concepts and pages: llm-layer facts weigh 1, RELATED 0.5,
    concept-MENTIONED_IN->page 0.3. Without the page edges the fact graph alone is too sparse
    (148 two-node islands): pages act as the co-occurrence "text units" of the paper."""
    cg = nx.Graph()
    for u, v, d in g.edges(data=True):
        if u == v or g.nodes[u].get("type") in EXCLUDE or g.nodes[v].get("type") in EXCLUDE:
            continue
        w = WEIGHTS["llm"] if d.get("layer") == "llm" else WEIGHTS.get(d.get("relation"), 0.0)
        if w:
            cg.add_edge(u, v, weight=cg.get_edge_data(u, v, {}).get("weight", 0.0) + w)
    return cg


def communities(cg: nx.Graph) -> list[list[str]]:
    """Louvain communities, oversize ones split once more; sorted largest first."""
    out = []
    for c in nx.community.louvain_communities(cg, weight="weight", seed=SEED):
        if len(c) > MAX_COMMUNITY:
            sub = nx.community.louvain_communities(cg.subgraph(c), weight="weight", seed=SEED)
            out += [s for s in sub if len(s) >= MIN_COMMUNITY]
        elif len(c) >= MIN_COMMUNITY:
            out.append(c)
    return sorted((sorted(c) for c in out), key=len, reverse=True)


def community_context(g: nx.MultiDiGraph, members: list[str], notes: dict) -> tuple[str, list[str]]:
    """Prompt text for one community: its llm-layer facts (+ evidence) and the notes of the
    pages that most of those facts come from. Returns (text, page slugs by fact count)."""
    mset = set(members)
    member_pages = {n[5:] for n in members if n.startswith("page:")}
    facts = [(u, v, d) for u, v, d in g.edges(data=True)
             if d.get("layer") == "llm" and u in mset and v in mset]
    counts = Counter(d.get("source", "") for *_, d in facts)
    pages = [s for s in sorted(set(counts) | member_pages, key=lambda s: (-counts[s], s)) if s]
    rank = {s: i for i, s in enumerate(pages)}
    facts.sort(key=lambda e: rank.get(e[2].get("source", ""), 99))
    label = lambda n: g.nodes[n].get("label", n)
    members = [n for n in members if not n.startswith("page:")]
    lines = [f'- {label(u)} -[{d["relation"]}]-> {label(v)} [{d.get("source", "")}]'
             + (f' "{d["evidence"][:160]}"' if d.get("evidence") else "") for u, v, d in facts[:MAX_FACTS]]
    note_lines = []
    for s in pages[:MAX_NOTE_PAGES]:
        n = notes.get(s)
        if n:
            note_lines.append(f"[{s}] {n.get('summary', '')}\n" + "\n".join(f"  - {f}" for f in n.get("facts", [])))
    text = "Concepts: " + ", ".join(label(n) for n in members[:40]) + "\n\nFacts:\n" + "\n".join(lines)
    if note_lines:
        text += "\n\nPage notes:\n" + "\n\n".join(note_lines)
    return text, pages


def build() -> dict:
    g = load()
    notes = json.loads(NOTES_FILE.read_text(encoding="utf-8")) if NOTES_FILE.exists() else {}
    cg = concept_graph(g)
    comms = communities(cg)
    jobs = [community_context(g, c, notes) for c in comms]
    jobs = [(c, ctx, pages) for c, (ctx, pages) in zip(comms, jobs) if pages]   # no facts -> nothing to report
    print(f"  concept graph: {cg.number_of_nodes()} nodes, {cg.number_of_edges()} edges -> "
          f"{len(comms)} communities, {len(jobs)} with facts; writing reports ...")
    llm.reset_usage()
    reports = llm.pmap(lambda job: llm.chat(job[1], system=REPORT_SYSTEM, tier="strong", max_tokens=900).strip(), jobs)
    u = llm.reset_usage()
    rows = []
    for i, ((members, _, pages), rep) in enumerate(zip(jobs, reports)):
        title = (re.search(r"^#\s*(.+)$", rep, re.M) or [None, f"community {i}"])[1].strip()
        rows.append({"id": i, "title": title, "size": len(members), "pages": pages,
                     "members": [g.nodes[n].get("label", n) for n in members if not n.startswith("page:")],
                     "report": rep})
    COMMUNITIES_FILE.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    sizes = [r["size"] for r in rows]
    stats = {"communities": len(rows), "concept_nodes": cg.number_of_nodes(),
             "size_max": max(sizes, default=0), "size_median": sorted(sizes)[len(sizes) // 2] if sizes else 0,
             "calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "llm_seconds": round(u.seconds, 1), "cost_usd": round(u.cost_usd(), 4)}
    from .compile_wiki import _save_index_cost
    _save_index_cost("global", stats)
    return stats


# --------------------------------------------------------------------------- query
@lru_cache(maxsize=1)
def _index() -> tuple[list[dict], BM25]:
    if not COMMUNITIES_FILE.exists():
        raise SystemExit("out/communities.json missing: run `python -m kb.global_rag --build` first")
    rows = json.loads(COMMUNITIES_FILE.read_text(encoding="utf-8"))
    return rows, BM25([tokenize(r["title"] + " " + " ".join(r["members"]) + " " + r["report"]) for r in rows])


@lru_cache(maxsize=1)
def _known() -> frozenset[str]:
    return frozenset(p["slug"] for p in load_pages())


def _map(question: str, report: str) -> list[dict]:
    raw = llm.chat(f"Community report:\n{report}\n\nQuestion: {question}", system=MAP_SYSTEM,
                   tier="fast", max_tokens=500)
    data = llm.parse_json(raw, default={})
    points = data.get("points", []) if isinstance(data, dict) else []
    out = []
    for p in points:
        try:
            score = float(p.get("score", 0))
        except (AttributeError, TypeError, ValueError):
            continue
        if score > 0 and str(p.get("text", "")).strip():
            out.append({"text": str(p["text"]).strip(), "score": score})
    return out


def global_context(question: str) -> tuple[str, list[str], list[str]]:
    """Map-reduce over the top community reports. Returns (context, cited page slugs, report titles)."""
    rows, bm25 = _index()
    top = [rows[i] for i, s in bm25.top(tokenize(question), TOP_COMMUNITIES) if s > 0]
    mapped = llm.pmap(lambda r: _map(question, r["report"]), top)
    points = sorted((p for ps in mapped for p in ps), key=lambda p: -p["score"])[:MAX_POINTS]
    context = "Community findings:\n" + "\n".join(f"- {p['text']}" for p in points) if points else ""
    cited = [s for s in re.findall(r"\[([a-z0-9][a-z0-9-]*)", context) if s in _known()]
    return context, list(dict.fromkeys(cited)), [r["title"] for r in top]


def answer(question: str, hybrid: bool = False) -> dict:
    """Global search. hybrid=True also adds the flat-RAG top-6 chunks (local detail + global view)."""
    context, pages, titles = global_context(question)
    if hybrid:
        chunks = get_retriever().search(question, 6)
        context += "\n\nPassages:\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in chunks)
        pages = list(dict.fromkeys(pages + [c["slug"] for c in chunks]))
    if not context.strip():
        return {"answer": "The documentation does not cover this.", "pages": [], "communities": titles,
                "context_tokens": 0}
    return {"answer": generate(question, context), "pages": pages, "communities": titles,
            "context_tokens": llm.approx_tokens(context)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--build", action="store_true", help="detect communities and write their reports")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.build:
        print(json.dumps(build(), indent=2))
    else:
        q = " ".join(args.question) or "Which centrality measures take link direction into account?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\ncommunities:", out["communities"], "\npages:", ", ".join(out["pages"]))
