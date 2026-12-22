import re

from src.bct_rag.retrieval.retriever import retrieve, graph_enhanced_retrieve
from src.bct_rag.retrieval.graph_retriever import format_graph_context, GraphRetriever
from src.bct_rag.llm.generator import generate

# Matches any two law-style references (YYYY-NN) in the question,
# regardless of surrounding phrasing or language, combined with a
# negation keyword anywhere in the sentence (English or French).
# Deliberately loose: this only needs to detect the SHAPE of the
# question, not parse full grammar — Claude Desktop may rephrase or
# translate the user's original question before calling the tool.
_LAW_REF_PATTERN = re.compile(r"\b(\d{4}[-\s]\d{1,3})\b")

_NEGATION_KEYWORDS = (
    "mais pas", "sans", "non ", "excluant", "à l'exclusion",
    "but not", "not ", "excluding", "except",
)


def _try_law_diff_query(question: str):
    """
    Detect 'which circulars cite law A but not law B' style questions
    and answer them directly from the graph — this question class
    depends on negation/set-difference logic across the whole corpus,
    which chunk-retrieval + generation cannot reliably answer (the
    correct source document may not even be in the vector top-k, and
    small local models don't reliably follow an abstention instruction
    when surface-level co-occurrence looks plausible).
    """

    law_refs = _LAW_REF_PATTERN.findall(question)

    has_negation = any(kw in question.lower() for kw in _NEGATION_KEYWORDS)

    if len(law_refs) != 2 or not has_negation:
        return None

    law_a = law_refs[0].replace(" ", "-")
    law_b = law_refs[1].replace(" ", "-")

    gr = GraphRetriever()
    rows = gr.find_circulars_citing_but_not(law_a, law_b)
    gr.close()

    if not rows:
        return (
            f"Aucune circulaire ne se base sur la loi n°{law_a} sans se baser également sur la loi n°{law_b}."
        )

    circulars = ", ".join(row["circular_reference"] for row in rows)

    return f"Circulaire(s) se basant sur la loi n°{law_a} mais pas sur la loi n°{law_b} : {circulars}"


# "Sur quelles lois se fonde la circulaire 2026-3 ?" / "Which laws is
# circular 2026-03 based on?": the question asks for LAWS ...
_LAWS_QUESTION_PATTERN = re.compile(
    r"\b(?:quelles?|which|what)\s+(?:sont\s+les\s+)?(?:lois|laws?)\b",
    re.IGNORECASE,
)

# ... of ONE circular or note, written 2026-3, 2026-03, n°2026-3, 2026/3.
_CIRCULAR_REF_PATTERN = re.compile(
    r"\b(?:circulaire|circular|note)\s*(?:n\s*°\s*|no\.?\s*)?(\d{4})\s*[-/]\s*(\d{1,3})\b",
    re.IGNORECASE,
)


def _try_circular_laws_query(question: str):
    """
    Answer "which laws does circular X rely on" from the graph's
    Circular -[:REFERENCES]-> Law edges.

    The graph context already carries these edges, but the local 7B
    model does not reliably use them (it answered with an unrelated
    article of another circular), so this lookup bypasses generation,
    like _try_law_diff_query. Returns None when the question has
    another shape or names a circular the graph does not contain, so
    the normal retrieval + generation path still handles it.
    """

    if not _LAWS_QUESTION_PATTERN.search(question):
        return None

    refs = _CIRCULAR_REF_PATTERN.findall(question)
    if len(refs) != 1:
        return None

    year, number = refs[0]
    circular_ref = f"{year}-{number.zfill(2)}"

    gr = GraphRetriever()
    rows = gr.find_laws_of_circular(circular_ref)
    gr.close()

    if not rows:
        return None

    laws = rows[0]["laws"]

    if not laws:
        return f"Le texte {circular_ref} ne cite aucune loi dans le corpus."

    law_list = ", ".join(f"loi n°{law}" for law in laws)

    return (
        f"Answer:\n- La circulaire {circular_ref} se fonde sur : {law_list}.\n\n"
        f"Sources:\n- Circular {circular_ref} (graphe de connaissances, relations REFERENCES)"
    )


def run():
    # Imported here so that querying (ask / MCP / evaluation) does not
    # require the heavy ingestion dependencies (docling, OCR).
    from src.bct_rag.ingestion.pipeline import run as ingest
    from src.bct_rag.indexing.index_qdrant import main as index_qdrant

    print("=" * 70)
    print("BCT RAG PIPELINE")
    print("=" * 70)

    ingest()

    index_qdrant()

    print("\nPipeline completed successfully.")


def ask_detailed(question: str, use_graph: bool = False) -> dict:
    """
    Same logic as ask(), but returns everything the evaluation needs:
    the answer, the retrieved documents, the graph context and which
    route produced the answer ("vector", "graph_enhanced" or
    "graph_router").
    """

    if use_graph:

        graph_answer = _try_law_diff_query(question)
        if graph_answer is None:
            graph_answer = _try_circular_laws_query(question)
        if graph_answer is not None:
            return {
                "answer": graph_answer,
                "docs": [],
                "graph_context": None,
                "route": "graph_router",
            }

        enriched = graph_enhanced_retrieve(question)
        docs = [item["vector_result"] for item in enriched]
        graph_context = format_graph_context(enriched)
        route = "graph_enhanced"

    else:
        docs = retrieve(question)
        graph_context = None
        route = "vector"

    print(f"Retrieved {len(docs)} chunks, generating answer...")

    answer = generate(question, docs, graph_context=graph_context)

    return {
        "answer": answer,
        "docs": docs,
        "graph_context": graph_context,
        "route": route,
    }


def ask(question: str, use_graph: bool = False):

    return ask_detailed(question, use_graph=use_graph)["answer"]


if __name__ == "__main__":
    run()