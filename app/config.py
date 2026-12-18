"""Central configuration. Every setting can be overridden with an environment variable
(or a .env file in the project root), so no secret ever lives in the code."""
import os
from pathlib import Path

try:  # optional: load .env when running locally
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
DOCS_DIR = Path(os.getenv("DOCS_DIR", DATA_DIR / "sample_docs"))
INDEX_DIR = Path(os.getenv("INDEX_DIR", DATA_DIR / "index"))
CACHE_DIR = Path(os.getenv("CACHE_DIR", DATA_DIR / "cache"))

# --- LLM (any OpenAI-compatible API: Groq, OpenAI, Gemini, Together, local Ollama...) ---
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
# A cheaper/faster model for bulk triple extraction (defaults to the main model)
EXTRACT_MODEL = os.getenv("EXTRACT_MODEL", LLM_MODEL)

# --- Embeddings ---
# "sentence-transformers" (real model) or "hash" (tiny offline fallback used in tests)
EMBED_BACKEND = os.getenv("EMBED_BACKEND", "sentence-transformers")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# --- Chunking ---
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))        # characters
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))  # characters

# --- Retrieval ---
TOP_K = int(os.getenv("TOP_K", "4"))                 # vector chunks
GRAPH_HOPS = int(os.getenv("GRAPH_HOPS", "2"))       # neighbourhood depth
MAX_GRAPH_FACTS = int(os.getenv("MAX_GRAPH_FACTS", "30"))
MAX_GRAPH_CHUNKS = int(os.getenv("MAX_GRAPH_CHUNKS", "4"))
ENTITY_MATCH_THRESHOLD = float(os.getenv("ENTITY_MATCH_THRESHOLD", "0.55"))

# --- Security ---
# Uploading / deleting documents requires this token (simple access control).
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))

for d in (DATA_DIR, INDEX_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)
