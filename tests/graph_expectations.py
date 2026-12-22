"""
Expected shape of the Neo4j graph, recomputed from data/chunks.json.

data/chunks.json is the source of truth: these helpers replay the rules
of src/bct_rag/graph/build_graph.py (passes 1-3) on the chunks alone,
without ever reading Neo4j, so integration tests can compare the real
graph against them instead of hard-coding counts that go stale every
time the corpus changes.

Neo4j MERGEs every node and edge, so each count here is a count of
DISTINCT keys, not of chunks.
"""

import json

from src.bct_rag.config import CHUNKS_FILE


def load_chunks(path=CHUNKS_FILE) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def expected_graph(chunks: list[dict]) -> dict:
    """
    Return {"nodes": {label: n}, "relationships": {type: n}} as
    build_graph.py would create them from `chunks`.
    """

    # Pass 1 — nodes.
    circulars = {c["circular_ref"] for c in chunks if c.get("circular_ref")}

    laws = {
        law
        for c in chunks
        for law in c.get("references", {}).get("laws", [])
    }

    articles = set()
    annexes = set()

    # Pass 3 — chunk links: (owner node key, chunk_id). Signature chunks
    # (and any other chunk_type) get no Chunk node.
    represented_by = set()

    for c in chunks:
        circular_ref = c.get("circular_ref")
        chunk_type = c.get("chunk_type")

        if not circular_ref:
            continue

        if chunk_type == "article" and c.get("article_number") is not None:
            key = ("Article", circular_ref, c["article_number"])
            articles.add(key)
        elif chunk_type == "annex" and c.get("annex_number") is not None:
            key = ("Annex", circular_ref, c["annex_number"])
            annexes.add(key)
        elif chunk_type in ("header", "preamble"):
            key = ("Circular", circular_ref)
        else:
            continue

        if c.get("chunk_id"):
            represented_by.add((key, c["chunk_id"]))

    # Pass 2 — Circular -> Law, Circular -> Circular (only if the target
    # circular is in the corpus), AMENDS (same rule).
    references = set()
    amends = set()

    for c in chunks:
        circular_ref = c.get("circular_ref")

        if not circular_ref:
            continue

        refs = c.get("references", {})

        for law in refs.get("laws", []):
            references.add((circular_ref, "Law", law))

        for other in refs.get("circulars", []):
            if other in circulars:
                references.add((circular_ref, "Circular", other))

        for other in refs.get("amendments", []):
            if other in circulars:
                amends.add((circular_ref, other))

    return {
        "nodes": {
            "Circular": len(circulars),
            "Law": len(laws),
            "Article": len(articles),
            "Annex": len(annexes),
            "Chunk": len({chunk_id for _, chunk_id in represented_by}),
        },
        "relationships": {
            "CONTAINS": len(articles) + len(annexes),
            "REPRESENTED_BY": len(represented_by),
            "REFERENCES": len(references),
            "AMENDS": len(amends),
        },
    }


def circulars_citing_law(chunks: list[dict], law_ref: str) -> set[str]:
    """Circulars that would get a REFERENCES edge to `law_ref`."""

    return {
        c["circular_ref"]
        for c in chunks
        if c.get("circular_ref")
        and law_ref in c.get("references", {}).get("laws", [])
    }
