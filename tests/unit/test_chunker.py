"""
Arabic article detection in the chunker.

The Arabic circular (Cir_2026_06_ar) uses "الفصل N" / "الفصل الأول" for
"Article N" / "Article premier". Docling's text layer for it is noisy
(repeated or detached "ل", headings glued to the previous paragraph),
and the samples below are taken from the real Docling output.
"""

import pytest

from src.bct_rag.ingestion.chunker import (
    chunk_markdown,
    detect_article,
    split_inline_arabic_articles,
    strip_article_heading,
)


@pytest.mark.parametrize(
    "line, expected",
    [
        ("- الفصل الأول -ي مكن للفلاحين", (1, "الأول")),
        ("## الفصل الأول- موضوع الّقد:", (1, "الأول")),
        ("الفصل 2 -يتق ّ  اختيار نظام التسوية", (2, "2")),
        ("الفصللللل -3 ت  بق أحك نام", (3, "3")),
        ("الفصل 4 -تتولى الب و  تسوية", (4, "4")),
        ("الفصلل لل -8 يتولى الب ك", (8, "8")),
        ("الفصل لل 10 -تتولى الب و", (10, "10")),
        ("الفصل -   13 يتولى  الب ك", (13, "13")),
        ("## الفصل 9 : المحاك  المختص ة", (9, "9")),
    ],
)
def test_detect_arabic_article(line, expected):
    assert detect_article(line) == expected


@pytest.mark.parametrize(
    "line",
    [
        "بالفصل 7 من   ا الم  ور",          # in-text reference, prefixed
        "الفصلين 4 و 5 من   ا الم  ور",       # dual form, a reference
        "## القس ل  الأول: ناا  سس لوية",      # section heading, not article
        "قانون المالية لس ة 2026",
    ],
)
def test_arabic_references_are_not_article_headings(line):
    assert detect_article(line) is None


def test_french_article_detection_unchanged():
    assert detect_article("Article premier") == (1, "premier")
    assert detect_article("## **Article 12**") == (12, "12")
    assert detect_article("- article 5 de la loi") is None


def test_split_inline_arabic_articles():
    line = (
        "الأن  ة الأخرى. الفصل 2 -يتق ّ  اختيار نظام التسوية. "
        "الفصللللل -3 ت  بق أحك نام وفق الفصل 59 من القانون وبالفصل 7 منه"
    )

    parts = split_inline_arabic_articles(line)

    assert len(parts) == 3
    assert parts[1].startswith("الفصل 2 -")
    assert parts[2].startswith("الفصللللل -3")
    # "الفصل 59 من" and "بالفصل 7" are references, not headings
    assert "الفصل 59 من القانون" in parts[2]


def test_split_leaves_plain_lines_alone():
    line = "Article 3 : les banques doivent ..."
    assert split_inline_arabic_articles(line) == [line]


def test_strip_article_heading_keeps_arabic_body():
    text = "- الفصل الأول -ي مكن ... القانون عدد 5 لس ة 2026"
    assert "القانون عدد 5" in strip_article_heading(text)


def test_strip_article_heading_drops_french_heading_line():
    assert strip_article_heading("Article 1\nVu l'article 1 ...") == "Vu l'article 1 ..."


ARABIC_DOC = """## منشور إلى البنوك عدد 6 لسنة 2026

بعد الاطلاع على القانون عدد 35 لسن ن ة 2016 المؤرخ في 25 أفريل 2016

## قرر ما يلي:

- الفصل الأول -ي مكن للفلاحين وفق القانون عدد 5 لس ة 2026 المؤرخ. الفصل 2 -يتق ّ  اختيار نظام التسوية.

الفصل 4 -تتولى الب و  تسوية وضعية الديون

## الملحق عدد 1 لمنشور البنك المركزي التونسي عدد 6 لسنة 2026

## الفصل الأول- موضوع الّقد:

## الفصل -2 المبلغ المتخلد بذمة المقترض
"""


def test_chunk_arabic_document_into_articles_and_annex():
    chunks = chunk_markdown(ARABIC_DOC, "2026-06", "banques", "Cir_2026_06_ar.pdf")

    articles = [c for c in chunks if c.chunk_type == "article"]
    annexes = [c for c in chunks if c.chunk_type == "annex"]

    assert [c.article_number for c in articles] == [1, 2, 4]
    assert articles[0].references["laws"] == ["2026-05"]

    # contract clauses inside the annex stay in the annex: no duplicate
    # article-1 / article-2 chunk ids
    assert len(annexes) == 1
    assert "الفصل -2 المبلغ" in annexes[0].text
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))

    header = next(c for c in chunks if c.chunk_type == "header")
    assert header.references["laws"] == ["2016-35"]


# ─────────────────────────────
# TITLE / OBJET (Markdown stripping)
# ─────────────────────────────

def test_title_and_objet_have_no_markdown_markers():
    from src.bct_rag.ingestion.chunker import extract_title_and_objet

    lines = [
        "## CIRCULAIRE AUX BANQUES N° 2026-1",
        "",
        "Objet :",
        "## Le Gouverneur de la Banque Centrale de Tunisie,",
        "**Réglementation des conditions de banque.**",
    ]

    title, objet = extract_title_and_objet(lines)

    assert title == "CIRCULAIRE AUX BANQUES N° 2026-1"
    assert objet == "Réglementation des conditions de banque."


def test_inline_objet_is_not_overwritten_by_following_lines():
    from src.bct_rag.ingestion.chunker import extract_title_and_objet

    lines = [
        "## CIRCULAIRE AUX BANQUES ET AUX ETABLISSEMENTS FINANCIERS N °2026-3",
        "",
        "Objet : Distribution des dividendes au titre de l'exercice 2025.",
        "",
        "## Le Gouverneur de la Banque Centrale de Tunisie,",
        "Considérant que les banques ...",
    ]

    assert extract_title_and_objet(lines)[1] == (
        "Distribution des dividendes au titre de l'exercice 2025."
    )


def test_objet_skips_separator_lines():
    from src.bct_rag.ingestion.chunker import extract_title_and_objet

    lines = ["Objet :", "***", "Mise en circulation d'un nouveau billet."]

    assert extract_title_and_objet(lines)[1] == "Mise en circulation d'un nouveau billet."


@pytest.mark.parametrize(
    "first_line",
    [
        "## Note aux Banques et à l'Office National des Postes N° 2026 - 43",
        "## منشور إلى البنوك عدد 6 لسنة 2026",
        "## مذكرة إلى الوسطاء   المقبولين والمؤسسات   المالية عدد 166 لسنة 2026",
    ],
)
def test_note_and_arabic_titles_are_detected(first_line):
    from src.bct_rag.ingestion.chunker import extract_title_and_objet

    title, _ = extract_title_and_objet(["Tunis, le 16 février 2026", first_line])

    assert title == first_line.removeprefix("## ")
