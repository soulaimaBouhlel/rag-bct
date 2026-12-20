import pytest

from src.bct_rag.graph.reference_extractor import (
    extract_laws,
    extract_circulars,
    extract_articles,
    extract_references,
    extract_annex_number,
)


def test_extract_laws():

    text = """
    Vu la loi n°2016-35 du 25 avril 2016,
    Vu la loi n°2016-48 du 11 juillet 2016.
    """

    result = extract_laws(text)

    assert "2016-35" in result
    assert "2016-48" in result


def test_extract_old_law():

    text = """
    Vu la loi n°94-14 du 31 janvier 1994.
    """

    result = extract_laws(text)

    assert "1994-14" in result


def test_extract_circulars():

    text = """
    Vu la circulaire n°91-22 du 17 décembre 1991.
    """

    result = extract_circulars(text)

    assert "1991-22" in result


def test_extract_articles():

    text = """
    notamment ses articles 63 et 66.
    """

    result = extract_articles(text)

    assert 63 in result
    assert 66 in result


def test_extract_all_references():

    text = """
    Vu la loi n°2016-35,
    Vu la loi n°2016-48,
    Vu la circulaire n°91-22,
    notamment son article 36.
    """

    result = extract_references(text)

    assert "2016-35" in result["laws"]
    assert "2016-48" in result["laws"]
    assert "1991-22" in result["circulars"]
    assert 36 in result["articles"]

def test_extract_annex_number():

    assert extract_annex_number("ANNEXE 1") == "1"
    assert extract_annex_number("ANNEXE I") == "I"
    assert extract_annex_number("ANNEXE A") == "A"
    assert extract_annex_number("Annexe n°2") == "2"


def test_extract_annex_number_missing():

    assert extract_annex_number("Voir en annexe.") is None
    assert extract_annex_number("Pas de référence ici.") is None

# ─────────────────────────────
# ARABIC LAW CITATIONS
# ─────────────────────────────

def test_extract_arabic_law_clean():
    text = "بعد الاطلاع على القانون عدد 35 لسنة 2016 المؤرخ في 25 أفريل 2016"

    assert extract_laws(text) == ["2016-35"]


@pytest.mark.parametrize(
    "text, expected",
    [
        # real Docling output from Cir_2026_06_ar / Note_2026_166_ar
        ("على القانون عدد 35 لسن ن ة 2016 المؤرخ", "2016-35"),
        ("وعلى الق نانون ع ندد 48 لسننن ن  نة 2016 المؤرخ", "2016-48"),
        ("وعلى القانون عدد 17 لسننن ة 2025 المؤرخ", "2025-17"),
        ("القانون عدد 5 لس ة 2026 المؤرخ في 11 مار 2026", "2026-05"),
        ("أةكا  القانون عدد 5 لسنة :2026", "2026-05"),
        ("من الفصل الأول من القانون عدد 5 لس ة )2026", "2026-05"),
        ("على القانون عدد 35 لسنننة 2016 والمتعلق", "2016-35"),
    ],
)
def test_extract_arabic_law_with_docling_spacing_noise(text, expected):
    assert extract_laws(text) == [expected]


def test_arabic_finance_law_title_and_decree_are_not_laws():
    # "قانون المالية لسنة 2026" has no number; "الأمر الحكومي عدد 390"
    # is a decree, not a law.
    text = "قانون المالية لس ة 2026 وعلى الأمر الحكومي ع ندد 390 لسننن ن  نة 2017"

    assert extract_laws(text) == []


def test_mixed_french_and_arabic_laws_are_deduplicated():
    text = "Vu la loi n°2016-35 ; القانون عدد 35 لسنة 2016 ; القانون عدد 48 لسنة 2016"

    assert extract_laws(text) == ["2016-35", "2016-48"]
