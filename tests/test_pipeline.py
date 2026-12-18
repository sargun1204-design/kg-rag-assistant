from pathlib import Path

from app import config
from app.graph_store import GraphStore, canonical_key
from app.ingest import split_text
from app.kg_extract import _clean, normalize_relation
from app.knowledge_base import KnowledgeBase
from app.llm import extract_json
from app.qa import answer
from app.retriever import retrieve

DOCS = Path(__file__).resolve().parent.parent / "data" / "sample_docs"


def test_chunking_respects_size_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = split_text(text, size=300, overlap=60)
    assert len(chunks) > 5
    assert all(len(c) <= 360 for c in chunks)
    assert chunks[0][-20:].split()[-1] in chunks[1]  # overlap carries text forward


def test_canonical_keys_merge_variants():
    assert canonical_key("The Transformer") == canonical_key("transformer")
    assert canonical_key("Long Short-Term Memory (LSTM)") == "long short-term memory"


def test_graph_entity_resolution_and_aliases():
    g = GraphStore()
    g.add_extraction({"entities": [{"name": "Long Short-Term Memory", "type": "Model", "aliases": ["LSTM"]}],
                      "triples": [{"head": "LSTM", "relation": "addresses", "tail": "vanishing gradient problem"}]}, "d::p1::c0")
    assert g.resolve("lstm", create=False) == "long short-term memory"
    assert g.g.number_of_edges() == 1
    assert g.link_entities("What does LSTM address?") == ["long short-term memory"]


def test_clean_rejects_garbage():
    out = _clean({"entities": [{"name": ""}, {"name": "BERT", "type": "Weird"}],
                  "triples": [{"head": "A", "relation": "Is Part Of!", "tail": "A"}, {"head": "A", "relation": "uses", "tail": "B"}]})
    assert out["entities"] == [{"name": "BERT", "type": "Other", "aliases": []}]
    assert out["triples"] == [{"head": "A", "relation": "uses", "tail": "B"}]
    assert normalize_relation("Developed At") == "developed_at"


def test_extract_json_handles_fences():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": 2} hope this helps') == {"a": 2}


def test_end_to_end_ingest_query_update_delete(tmp_path):
    kb = KnowledgeBase(index_dir=tmp_path)
    kb.ingest_folder(DOCS, verbose=False)
    s = kb.stats()
    assert len(s["documents"]) == 7 and s["chunks"] > 7 and s["graph"]["edges"] > 20

    for mode in ("vector", "graph", "hybrid"):
        ctx = retrieve(kb, "Who proposed batch normalization at Google?", mode=mode)
        assert not ctx.is_empty(), mode
    res = answer(kb, "Who introduced ResNet at Microsoft Research?", mode="hybrid")
    assert res["status"] == "answered" and res["sources"][0]["doc_id"].endswith(".txt")

    # persistence round-trip
    kb2 = KnowledgeBase(index_dir=tmp_path).load()
    assert kb2.stats()["graph"]["edges"] == s["graph"]["edges"]

    # re-ingesting the same file replaces it (no duplicates)
    before = kb.stats()["chunks"]
    r = kb.ingest_file(DOCS / "05_bert_and_gpt.txt")
    assert r["replaced_existing"] and kb.stats()["chunks"] == before

    # deletion removes chunks and edges from that document only
    kb.remove_document("05_bert_and_gpt.txt")
    assert "05_bert_and_gpt.txt" not in kb.stats()["documents"]
    assert all(not d["chunk_id"].startswith("05_bert") for _, _, d in kb.graph.g.edges(data=True))


def test_api(tmp_path):
    from fastapi.testclient import TestClient

    import app.api as api_mod

    kb = KnowledgeBase(index_dir=tmp_path)
    kb.ingest_file(DOCS / "04_attention_and_transformer.txt")
    api_mod.kb = kb
    client = TestClient(api_mod.app)

    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/query", json={"question": "What is the Transformer?", "mode": "hybrid"})
    assert r.status_code == 200 and r.json()["status"] == "answered"
    assert client.post("/query", json={"question": "hi", "mode": "x"}).status_code == 422
    assert client.post("/query", json={"question": "What is it?", "mode": "nonsense"}).status_code == 422
    assert client.get("/graph/search", params={"q": "trans"}).status_code == 200
    # access control on uploads
    assert client.post("/documents", files={"file": ("a.txt", b"hello")}).status_code == 401
    assert client.post("/documents", files={"file": ("a.exe", b"x")}, headers={"X-Admin-Token": "secret"}).status_code == 415
    job = client.post("/documents", files={"file": ("new.txt", b"Ada Lovelace wrote the first program. Charles Babbage designed the Analytical Engine.")},
                      headers={"X-Admin-Token": "secret"}).json()
    import time
    for _ in range(50):
        st = client.get(f"/jobs/{job['job_id']}").json()
        if st["state"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert st["state"] == "done", st
    assert "new.txt" in client.get("/stats").json()["documents"]
    assert client.delete("/documents/new.txt", headers={"X-Admin-Token": "secret"}).status_code == 200
