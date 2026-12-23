"""
run_eval must survive a failing question (e.g. an Ollama ReadTimeout):
the run goes on, the question is marked as an error, left out of the
averages, and listed in the report.
"""

import httpx

from src.bct_rag.evaluation.run_eval import run, to_markdown


ITEMS = [
    {
        "id": "ok_question",
        "category": "single_doc",
        "question": "ok ?",
        "expected_chunks": ["Cir_2026_03_fr-article-1"],
        "facts": ["2026-03"],
        "circulars": ["2026-03"],
    },
    {
        "id": "slow_question",
        "category": "single_doc",
        "question": "slow ?",
        "expected_chunks": ["Cir_2026_03_fr-article-1"],
        "facts": ["2026-03"],
        "circulars": ["2026-03"],
    },
]


def fake_ask(question, use_graph=False):
    # Fails in Phase 2 only, like the real dividend_conditions timeout.
    if question == "slow ?" and use_graph:
        raise httpx.ReadTimeout("timed out")

    return {
        "answer": "Answer: circulaire 2026-03, article 1.",
        "docs": [{"payload": {"chunk_id": "Cir_2026_03_fr-article-1"}}],
        "graph_context": "",
        "route": "graph_enhanced" if use_graph else "vector",
    }


def test_run_continues_after_a_failing_question():
    report = run(ITEMS, ask_fn=fake_ask)

    p1 = report["phases"]["phase1_vector"]
    p2 = report["phases"]["phase2_graph"]

    assert [r["id"] for r in p1] == [r["id"] for r in p2] == ["ok_question", "slow_question"]
    assert all(r["route"] != "error" for r in p1)

    failed = p2[1]
    assert failed["route"] == "error"
    assert failed["error"] == "ReadTimeout: timed out"
    assert failed["answer"] is None
    assert failed["correct"] is None and failed["latency_s"] is None


def test_failed_question_is_left_out_of_the_averages():
    report = run(ITEMS, ask_fn=fake_ask)

    p1, p2 = report["summary"]["phase1_vector"], report["summary"]["phase2_graph"]

    assert (p1["errors"], p2["errors"]) == (0, 1)
    assert p1["accuracy"] == p2["accuracy"] == 1.0
    assert p2["questions"] == 2
    assert p2["mean_latency_llm_s"] is not None


def test_report_marks_failed_questions():
    md = to_markdown(run(ITEMS, ask_fn=fake_ask))

    assert "Errors: Phase 1 0, Phase 2 1" in md
    assert "| slow_question | single_doc | ✅ | ⚠️ error |" in md
    assert "## Errors" in md
    assert "| phase2_graph | slow_question | ReadTimeout: timed out |" in md


def test_report_has_no_error_section_when_everything_succeeds():
    md = to_markdown(run(ITEMS[:1], ask_fn=fake_ask))

    assert "Errors" not in md
