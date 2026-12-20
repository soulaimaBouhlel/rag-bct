"""
config.py must only describe settings the code actually uses.

It used to declare BAAI/bge-m3 (1024 dims) and LanceDB settings left
over from an early prototype, while the real embedder is
intfloat/multilingual-e5-base stored in Qdrant.
"""

from src.bct_rag import config
from src.bct_rag.embedding import embedder


STALE_SETTINGS = [
    "EMBED_MODEL",
    "EMBED_DIM",
    "EMBED_BATCH",
    "LANCEDB_DIR",
    "TABLE_NAME",
    "MAX_CHUNK_TOKENS",
]


def test_no_stale_settings():
    leftover = [name for name in STALE_SETTINGS if hasattr(config, name)]
    assert leftover == []


def test_no_bge_or_lancedb_mention():
    source = open(config.__file__, encoding="utf-8").read().lower()
    assert "bge" not in source
    assert "lancedb" not in source


def test_embedder_model_is_multilingual_e5():
    assert embedder.MODEL_NAME == "intfloat/multilingual-e5-base"
