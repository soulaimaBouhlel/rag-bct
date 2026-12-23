"""
Central configuration — all paths and constants live here.
Import this everywhere instead of hardcoding strings.
"""
from pathlib import Path

# ── Root paths ────────────────────────────────────────────────────────────────
ROOT_DIR       = Path(__file__).resolve().parents[2]   # STAGE26/
DATA_DIR       = ROOT_DIR / "data"
PDF_DIR        = DATA_DIR / "pdfs"
CHUNKS_FILE    = DATA_DIR / "chunks.json"

# Embedding model, chunk size limits and the Qdrant collection are defined
# next to the code that uses them: embedding/embedder.py (MODEL_NAME =
# intfloat/multilingual-e5-base), ingestion/chunker.py (MAX_TOKENS) and
# indexing/index_qdrant.py.

# ── LLM ──────────────────────────────────────────────────────────────────────
OLLAMA_MODEL   = "qwen2.5:7b"
OLLAMA_BASE    = "http://localhost:11434"
