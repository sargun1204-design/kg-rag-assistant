"""Stage 3b: extract a knowledge graph (entities + relationships) from each chunk with an LLM.

Output per chunk:
  entities: [{"name": "BERT", "type": "Model", "aliases": ["Bidirectional Encoder ..."]}]
  triples:  [{"head": "BERT", "relation": "based_on", "tail": "Transformer"}]

Results are cached on disk by a hash of the chunk text, so re-running ingestion
(or re-deploying) never pays for the same LLM call twice.
"""
import json
import re

from app import config, llm
from app.ingest import text_hash

ENTITY_TYPES = ["Person", "Organization", "Model", "Method", "Concept", "Dataset", "Paper", "Task", "Event", "Other"]

EXTRACTION_PROMPT = """You build a knowledge graph from text.
Extract the important ENTITIES and the RELATIONSHIPS between them that are explicitly stated in the text.

Rules:
- Entity types must be one of: {types}.
- Use the most complete common name for each entity (e.g. "Long Short-Term Memory"), and put abbreviations in "aliases" (e.g. ["LSTM"]).
- Relations are short lowercase snake_case verbs, e.g. introduced_by, developed_at, based_on, uses, won, trained_on, extends, part_of, published_in, proposed, affiliated_with, improves_on, applied_to.
- Use years as attributes in relations only when stated, e.g. relation "introduced_in_year" with tail "2017".
- Only extract facts stated in the text. Do NOT use outside knowledge. Do NOT invent facts.
- Every head and tail of a triple must also appear in "entities".

Return ONLY JSON in this exact format:
{{"entities": [{{"name": "...", "type": "...", "aliases": ["..."]}}],
  "triples": [{{"head": "...", "relation": "...", "tail": "..."}}]}}

TEXT:
\"\"\"{text}\"\"\""""


def normalize_relation(rel: str) -> str:
    rel = re.sub(r"[^a-z0-9]+", "_", (rel or "").lower()).strip("_")
    return rel[:40] or "related_to"


def _clean(result):
    """Validate the LLM output so a bad response can never corrupt the graph."""
    if not isinstance(result, dict):
        return {"entities": [], "triples": []}
    entities = []
    for e in result.get("entities", []) or []:
        if isinstance(e, dict) and isinstance(e.get("name"), str) and e["name"].strip():
            etype = e.get("type") if e.get("type") in ENTITY_TYPES else "Other"
            aliases = [a for a in (e.get("aliases") or []) if isinstance(a, str) and a.strip()]
            entities.append({"name": e["name"].strip()[:120], "type": etype, "aliases": aliases[:5]})
    triples = []
    for t in result.get("triples", []) or []:
        if not isinstance(t, dict):
            continue
        h, r, tl = t.get("head"), t.get("relation"), t.get("tail")
        if all(isinstance(x, (str, int)) and str(x).strip() for x in (h, r, tl)):
            if str(h).strip().lower() != str(tl).strip().lower():
                triples.append({"head": str(h).strip()[:120], "relation": normalize_relation(str(r)), "tail": str(tl).strip()[:120]})
    return {"entities": entities, "triples": triples}


def extract_from_chunk(text: str, use_cache=True):
    model = config.llm_settings()["extract_model"]
    key = f"{model}::{text_hash(text)}"
    cache_file = config.CACHE_DIR / f"kg_{text_hash(key)}.json"
    if use_cache and cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    messages = [
        {"role": "system", "content": "You are a precise information-extraction system that outputs only JSON."},
        {"role": "user", "content": EXTRACTION_PROMPT.format(types=", ".join(ENTITY_TYPES), text=text)},
    ]
    result = _clean(llm.chat_json(messages, model=model))
    cache_file.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result
