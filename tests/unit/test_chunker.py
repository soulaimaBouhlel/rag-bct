"""
Title / objet extraction in the chunker.

Docling emits Markdown headings ("## CIRCULAIRE AUX BANQUES ..."); the
markers must not end up in the stored title (Qdrant payload, Neo4j
Circular.title), and must not break the objet detection.
"""

import pytest

from src.bct_rag.ingestion.chunker import extract_title_and_objet


def test_title_and_objet_have_no_markdown_markers():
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
    lines = ["Objet :", "***", "Mise en circulation d'un nouveau billet."]

    assert extract_title_and_objet(lines)[1] == "Mise en circulation d'un nouveau billet."


@pytest.mark.parametrize(
    "first_line",
    [
        "## Note aux Banques et à l'Office National des Postes N° 2026 - 43",
        "## NOTE AUX BANQUES, A L'OFFICE NATIONAL DES POSTES N°2026132 du 5 mai 2026",
    ],
)
def test_note_titles_are_detected(first_line):
    title, _ = extract_title_and_objet(["Tunis, le 16 février 2026", first_line])

    assert title == first_line.removeprefix("## ")


def test_title_split_over_two_lines_is_joined():
    # Real Docling output of Cir_2021_05_fr.pdf
    lines = [
        "## CIRCULAIRE",
        "",
        "## AUX BANQUES ET AUX ETABLISSMENTS FINANCIERS N° 2021-05",
        "",
        "Objet",
        "",
        ": Cadre de gouvernance des banques et des établissements financiers.",
    ]

    title, objet = extract_title_and_objet(lines)

    assert title == "CIRCULAIRE AUX BANQUES ET AUX ETABLISSMENTS FINANCIERS N° 2021-05"
    assert objet == "Cadre de gouvernance des banques et des établissements financiers."


def test_objet_colon_on_its_own_line_is_stripped():
    # Real Docling output of Cir_2018_06_fr.pdf
    lines = [
        "## CIRCULAIRE AUX BANQUES ET AUX ETABLISSEMENTS FINANCIERS N°2018-06",
        "Objet",
        ": Normes d'adéquation des fonds propres.",
        "## Le Gouverneur de la Banque Centrale de Tunisie,",
    ]

    assert extract_title_and_objet(lines) == (
        "CIRCULAIRE AUX BANQUES ET AUX ETABLISSEMENTS FINANCIERS N°2018-06",
        "Normes d'adéquation des fonds propres.",
    )
