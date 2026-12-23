import json
from collections import defaultdict

import pytest

from src.bct_rag.config import CHUNKS_FILE
from src.bct_rag.retrieval.parent_child import (
    MAX_PARENT_CHARS,
    cap_parent_children,
    get_parent_id,
    group_hits_by_parent,
    sort_children,
    merge_children,
)


def make_hit(
    chunk_id,
    text,
    parent_chunk=None,
    chunk_index=None,
):
    return {
        "payload": {
            "chunk_id": chunk_id,
            "text": text,
            "parent_chunk": parent_chunk,
            "chunk_index": chunk_index,
        },
        "score": 0.90,
    }


def test_split_chunk_returns_parent_id():

    payload = {
        "chunk_id": "article-20-2",
        "parent_chunk": "article-20",
    }

    assert get_parent_id(payload) == "article-20"


def test_unsplit_chunk_uses_itself_as_parent():

    payload = {
        "chunk_id": "article-5",
        "parent_chunk": None,
    }

    assert get_parent_id(payload) == "article-5"


def test_group_hits_by_parent():

    hits = [
        make_hit(
            "article-20-2",
            "part two",
            "article-20",
            1,
        ),
        make_hit(
            "article-20-1",
            "part one",
            "article-20",
            0,
        ),
        make_hit(
            "article-5",
            "article five",
            None,
            0,
        ),
    ]

    groups = group_hits_by_parent(hits)

    assert set(groups.keys()) == {
        "article-20",
        "article-5",
    }

    assert len(groups["article-20"]) == 2
    assert len(groups["article-5"]) == 1


def test_sort_children():

    children = [
        make_hit(
            "article-20-3",
            "third",
            "article-20",
            2,
        ),
        make_hit(
            "article-20-1",
            "first",
            "article-20",
            0,
        ),
        make_hit(
            "article-20-2",
            "second",
            "article-20",
            1,
        ),
    ]

    ordered = sort_children(children)

    assert [
        hit["payload"]["chunk_id"]
        for hit in ordered
    ] == [
        "article-20-1",
        "article-20-2",
        "article-20-3",
    ]


def test_merge_children_in_correct_order():

    children = [
        make_hit(
            "article-20-2",
            "Second part.",
            "article-20",
            1,
        ),
        make_hit(
            "article-20-1",
            "First part.",
            "article-20",
            0,
        ),
        make_hit(
            "article-20-3",
            "Third part.",
            "article-20",
            2,
        ),
    ]

    result = merge_children(children)

    assert result == (
        "First part.\n\n"
        "Second part.\n\n"
        "Third part."
    )

# ─────────────────────────────
# PARENT SIZE CAP
# ─────────────────────────────

def make_parent(n, size):
    """n children of `size` chars each, parent "annex-1"."""
    return [
        make_hit(f"annex-1-{i}", str(i % 10) * size, "annex-1", i)
        for i in range(1, n + 1)
    ]


def ids(children):
    return [hit["payload"]["chunk_id"] for hit in children]


def test_cap_keeps_small_parent_whole():
    children = make_parent(3, 100)

    kept, truncated = cap_parent_children(children[::-1], [children[1]], max_chars=1000)

    assert truncated is False
    assert ids(kept) == ["annex-1-1", "annex-1-2", "annex-1-3"]


def test_cap_large_parent_keeps_matches_and_neighbours_in_order():
    children = make_parent(10, 100)
    matched = [children[6], children[2]]  # annex-1-7, annex-1-3

    kept, truncated = cap_parent_children(children, matched, max_chars=700)

    assert truncated is True
    assert ids(kept) == [
        "annex-1-2", "annex-1-3", "annex-1-4",
        "annex-1-6", "annex-1-7", "annex-1-8",
    ]
    assert len(merge_children(kept)) <= 700


def test_cap_drops_neighbours_when_window_is_still_too_long():
    children = make_parent(10, 100)
    matched = [children[6], children[2]]

    kept, truncated = cap_parent_children(children, matched, max_chars=300)

    assert truncated is True
    assert ids(kept) == ["annex-1-3", "annex-1-7"]


def test_cap_neighbours_stop_at_parent_edges():
    children = make_parent(10, 100)

    kept, _ = cap_parent_children(children, [children[0]], max_chars=500)

    assert ids(kept) == ["annex-1-1", "annex-1-2"]


# Real corpus: Qdrant payloads are the chunks.json records.
CORPUS_PARENTS = defaultdict(list)
for _chunk in json.loads(CHUNKS_FILE.read_text(encoding="utf-8")):
    CORPUS_PARENTS[get_parent_id(_chunk)].append({"payload": _chunk, "score": 0.0})

OVERSIZED = ["Cir_2018_06_fr-annex-1", "Cir_2026_04_fr-annex-1", "Cir_2021_05_fr-annex-3"]


@pytest.mark.parametrize("parent_id", OVERSIZED)
def test_cap_applies_to_each_oversized_corpus_annex(parent_id):
    children = sort_children(CORPUS_PARENTS[parent_id])
    matched = children[1]  # e.g. Cir_2018_06_fr-annex-1-2, the hit that timed out

    assert len(merge_children(children)) > MAX_PARENT_CHARS

    kept, truncated = cap_parent_children(children, [matched])
    text = merge_children(kept)

    assert truncated is True
    assert len(text) <= MAX_PARENT_CHARS
    assert matched["payload"]["text"] in text


def test_cap_leaves_every_other_corpus_parent_whole():
    for parent_id, children in CORPUS_PARENTS.items():
        if parent_id in OVERSIZED:
            continue

        kept, truncated = cap_parent_children(children, children[:1])

        assert truncated is False, parent_id
        assert len(kept) == len(children), parent_id
