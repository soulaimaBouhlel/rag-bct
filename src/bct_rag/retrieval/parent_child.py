from collections import defaultdict


def get_parent_id(payload: dict) -> str:
    """
    Return the logical parent ID for a retrieved chunk.

    For chunks produced by the current chunker:
    - split chunks have a `parent_chunk`
    - unsplit chunks may have `parent_chunk=None`

    If there is no parent_chunk, the chunk itself is
    treated as the parent.
    """

    parent_id = payload.get("parent_chunk")

    if parent_id:
        return parent_id

    return payload["chunk_id"]


def group_hits_by_parent(hits: list[dict]) -> dict[str, list[dict]]:
    """
    Group retrieved child chunks by their parent ID.

    Input:
        [
            {"payload": {...}, "score": 0.91},
            {"payload": {...}, "score": 0.88},
        ]

    Output:
        {
            "article-1": [...],
            "article-2": [...]
        }
    """

    groups = defaultdict(list)

    for hit in hits:
        payload = hit["payload"]

        parent_id = get_parent_id(payload)

        groups[parent_id].append(hit)

    return dict(groups)


def sort_children(children: list[dict]) -> list[dict]:
    """
    Sort child chunks according to their original chunk order.
    """

    return sorted(
        children,
        key=lambda hit: (
            hit["payload"].get("chunk_index") or 0
        ),
    )


def merge_children(children: list[dict]) -> str:
    """
    Merge child chunks into one parent document.

    Children are sorted using chunk_index before merging.
    """

    ordered = sort_children(children)

    return "\n\n".join(
        hit["payload"]["text"]
        for hit in ordered
    )

# Above this size, a reconstructed parent is not sent whole to the LLM.
# Three annexes of the 9-PDF corpus are 11k-33k chars (2018-06 annex 1,
# 2026-04 annex 1, 2021-05 annex 3): sent whole, one of them made a
# single prompt ~35k chars, which timed out on a CPU-only Ollama. Every
# other parent is below 5.7k chars, so this only touches those annexes.
MAX_PARENT_CHARS = 6000


def cap_parent_children(
    all_children: list[dict],
    matched_children: list[dict],
    max_chars: int = MAX_PARENT_CHARS,
) -> tuple[list[dict], bool]:
    """
    Choose which children of a parent go into the context.

    - Parent text <= max_chars: every child (unchanged behavior).
    - Otherwise: the children the vector search actually matched plus
      their immediate neighbours (one before, one after), in document
      order; if even that exceeds max_chars, the matched children only.

    Returns (children to merge, truncated?).
    """

    ordered = sort_children(all_children)

    if len(merge_children(ordered)) <= max_chars:
        return ordered, False

    matched_ids = {hit["payload"]["chunk_id"] for hit in matched_children}

    positions = [
        i for i, hit in enumerate(ordered)
        if hit["payload"]["chunk_id"] in matched_ids
    ]

    if not positions:
        # Matched children absent from the parent listing: keep them.
        return sort_children(matched_children), True

    window = sorted({
        j
        for i in positions
        for j in (i - 1, i, i + 1)
        if 0 <= j < len(ordered)
    })

    kept = [ordered[j] for j in window]

    if len(merge_children(kept)) > max_chars:
        kept = [ordered[i] for i in positions]

    return kept, True
