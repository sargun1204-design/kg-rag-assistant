"""Tests run fully offline: hash embeddings + a fake LLM, in a temporary index folder."""
import os
import re
import tempfile

_tmp = tempfile.mkdtemp()
os.environ["EMBED_BACKEND"] = "hash"
os.environ["INDEX_DIR"] = os.path.join(_tmp, "index")
os.environ["CACHE_DIR"] = os.path.join(_tmp, "cache")
os.environ["DATA_DIR"] = _tmp
os.environ["LLM_API_KEY"] = "test"
os.environ["ADMIN_TOKEN"] = "secret"

import pytest  # noqa: E402

from app import llm  # noqa: E402


def fake_chat_json(messages, model=None, max_tokens=1500):
    prompt = messages[-1]["content"]
    if "knowledge graph" in messages[-1]["content"] or "build a knowledge graph" in prompt:
        text = prompt.split('TEXT:\n"""', 1)[-1]
        names = list(dict.fromkeys(re.findall(r"\b[A-Z][A-Za-z0-9\-]+(?: [A-Z][A-Za-z0-9\-]+)*", text)))[:12]
        ents = [{"name": n, "type": "Other", "aliases": []} for n in names]
        triples = [{"head": a, "relation": "mentioned_with", "tail": b} for a, b in zip(names, names[1:])]
        return {"entities": ents, "triples": triples}
    # answer generation: cite S1 if there is a source
    if "[S1]" in prompt:
        return {"status": "answered", "answer": "Fake answer [S1].", "citations": ["S1"], "clarifying_question": ""}
    return {"status": "not_found", "answer": "Not in sources.", "citations": [], "clarifying_question": ""}


@pytest.fixture(autouse=True)
def _fake_llm(monkeypatch):
    monkeypatch.setattr(llm, "chat_json", fake_chat_json)
