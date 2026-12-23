"""
Unit tests for the "which laws does circular X rely on" graph route.

Neo4j is replaced by an in-memory graph built from data/chunks.json
(the same references the real graph is built from); the LLM and
Qdrant are never called.
"""

import json
from collections import defaultdict

import pytest

import src.bct_rag.pipeline as pipeline
from src.bct_rag.config import CHUNKS_FILE

CHUNKS = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))


class InMemoryGraphRetriever:
    def __init__(self):
        self.laws = defaultdict(set)
        for chunk in CHUNKS:
            self.laws[chunk["circular_ref"]]
            for law in chunk.get("references", {}).get("laws", []):
                self.laws[chunk["circular_ref"]].add(law)

    def find_laws_of_circular(self, circular_ref):
        if circular_ref not in self.laws:
            return []
        return [{"circular_reference": circular_ref,
                 "laws": sorted(self.laws[circular_ref])}]

    def find_circulars_citing_but_not(self, law_ref, excluded_law_ref):
        return [
            {"circular_reference": c}
            for c in sorted(self.laws)
            if law_ref in self.laws[c] and excluded_law_ref not in self.laws[c]
        ]

    def close(self):
        pass


@pytest.fixture
def fake_graph(monkeypatch):
    monkeypatch.setattr(pipeline, "GraphRetriever", InMemoryGraphRetriever)


@pytest.mark.parametrize(
    "question",
    [
        "Sur quelles lois se fonde la circulaire 2026-3 ?",
        "Sur quelles lois se fonde la circulaire 2026-03 ?",
        "Quelles lois sont citées par la circulaire n°2026-3 ?",
        "Which laws is circular 2026-03 based on?",
        "Sur quelles lois se base la circulaire 2026/3 ?",
    ],
)
def test_router_lists_laws_of_circular(fake_graph, question):
    answer = pipeline._try_circular_laws_query(question)

    assert answer is not None
    assert "2016-35" in answer
    assert "2016-48" in answer
    assert "2026-03" in answer


def test_router_matches_the_corpus(fake_graph):
    expected = InMemoryGraphRetriever().laws["2018-06"]
    answer = pipeline._try_circular_laws_query("Quelles lois cite la circulaire 2018-06 ?")

    for law in expected:
        assert law in answer


@pytest.mark.parametrize(
    "question",
    [
        # law-diff and intersection questions: other shapes
        "Quelles circulaires se basent sur la loi n°2016-35 mais pas sur la loi n°2016-48 ?",
        "Quelles circulaires se basent à la fois sur la loi n°2016-35 et sur la loi n°2016-48 ?",
        # content questions about a circular
        "Quelles sont les conditions de distribution des dividendes ?",
        "Que dit l'article 1 de la circulaire 2026-03 ?",
        # laws asked about two circulars at once
        "Quelles lois citent les circulaires 2026-03 et 2018-06 ?",
    ],
)
def test_router_does_not_intercept_other_questions(fake_graph, question):
    assert pipeline._try_circular_laws_query(question) is None


def test_unknown_circular_falls_back_to_generation(fake_graph):
    assert pipeline._try_circular_laws_query("Sur quelles lois se fonde la circulaire 2030-99 ?") is None


def test_ask_detailed_uses_route_without_retrieval(fake_graph, monkeypatch):
    def must_not_be_called(*args, **kwargs):
        raise AssertionError("retrieval/generation must be bypassed")

    monkeypatch.setattr(pipeline, "graph_enhanced_retrieve", must_not_be_called)
    monkeypatch.setattr(pipeline, "generate", must_not_be_called)

    result = pipeline.ask_detailed("Sur quelles lois se fonde la circulaire 2026-3 ?", use_graph=True)

    assert result["route"] == "graph_router"
    assert "2016-35" in result["answer"] and "2016-48" in result["answer"]


def test_phase1_never_uses_route(monkeypatch):
    monkeypatch.setattr(pipeline, "retrieve", lambda q: [])
    monkeypatch.setattr(pipeline, "generate", lambda q, docs, graph_context=None: "x")

    result = pipeline.ask_detailed("Sur quelles lois se fonde la circulaire 2026-3 ?", use_graph=False)

    assert result["route"] == "vector"
