"""Streamlit user interface. It only talks to the FastAPI backend over HTTP (API_URL),
so frontend and backend are cleanly separated.

Run:  streamlit run frontend/streamlit_app.py
"""
import os
import re
import socket
import sys
import threading
import time
from pathlib import Path

import requests
import streamlit as st
from pyvis.network import Network

st.set_page_config(page_title="KG-RAG Assistant", page_icon="🕸️", layout="wide")

# Make the project root importable (Streamlit only adds the frontend/ folder to the path)
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# On Streamlit Community Cloud, secrets are set in the app settings; copy them into
# environment variables so the backend (app/config.py) can read them.
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, (str, int, float)):
            os.environ.setdefault(_k, str(_v))
except Exception:
    pass  # no secrets file locally -> .env is used instead

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
BACKEND_PORT = 8000


def _port_open(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


@st.cache_resource(show_spinner="Starting the AI backend (first load can take a minute)...")
def start_embedded_backend():
    """If no backend is running (e.g. on Streamlit Cloud, which runs a single process),
    start the FastAPI backend inside this process on a background thread.
    Locally, if you already run uvicorn in another terminal, that one is used instead."""
    if _port_open(BACKEND_PORT):
        return "external"
    import uvicorn
    from app.api import app as fastapi_app

    server = uvicorn.Server(uvicorn.Config(fastapi_app, host="127.0.0.1", port=BACKEND_PORT, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(180):
        if _port_open(BACKEND_PORT):
            return "embedded"
        time.sleep(1)
    return "failed"


if API_URL == f"http://localhost:{BACKEND_PORT}":
    start_embedded_backend()
TYPE_COLORS = {"Person": "#e07a5f", "Organization": "#3d5a80", "Model": "#81b29a", "Method": "#f2cc8f",
               "Concept": "#9c89b8", "Dataset": "#5fa8d3", "Paper": "#b5838d", "Task": "#6d6875",
               "Event": "#e5989b", "Other": "#adb5bd"}
STATUS_BADGE = {"answered": ("✅ Answered", "green"), "not_found": ("🚫 Not found in documents", "orange"),
                "ambiguous": ("❓ Ambiguous question", "violet")}



# ---------------- helpers ----------------
def api(method, path, **kw):
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=kw.pop("timeout", 300), **kw)
    except requests.RequestException as e:
        st.error(f"Cannot reach the backend at {API_URL}: {e}")
        return None
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail")
        except Exception:
            detail = r.text
        st.error(f"Error {r.status_code}: {detail}")
        return None
    return r.json()


def safe(text):
    """Entity names come from documents/LLM output: strip characters that could inject HTML."""
    return re.sub(r"[<>&\"'`]", "", str(text))[:80]


def draw_graph(sub, highlight=(), height=480):
    if not sub or not sub.get("nodes"):
        st.info("No graph nodes to show for this result.")
        return
    net = Network(height=f"{height}px", width="100%", directed=True, bgcolor="#ffffff", font_color="#222")
    net.barnes_hut(gravity=-4000, spring_length=140)
    hl = {h.lower() for h in highlight}
    for n in sub["nodes"]:
        big = n["label"].lower() in hl
        net.add_node(n["id"], label=safe(n["label"]), title=f"{safe(n['label'])} ({n['type']})",
                     color=TYPE_COLORS.get(n["type"], "#adb5bd"), size=28 if big else 16,
                     borderWidth=4 if big else 1)
    for e in sub["edges"]:
        net.add_edge(e["source"], e["target"], label=safe(e["relation"]), title=safe(e["relation"]), arrows="to", font={"size": 10})
    html = net.generate_html(notebook=False)
    if hasattr(st, "iframe"):          # Streamlit >= 1.50
        st.iframe(html, height=height + 20)
    else:                              # older Streamlit
        import streamlit.components.v1 as components
        components.html(html, height=height + 20)


def render_answer(text, sources):
    """Turn [S1] markers into readable tags."""
    labels = {s["label"]: f"{s['doc_id']} p.{s['page']}" for s in sources}
    return re.sub(r"\[(S\d+)\]", lambda m: f" **[{m.group(1)}]**" if m.group(1) in labels else "", text)


def show_result(res, compact=False):
    label, color = STATUS_BADGE.get(res["status"], (res["status"], "gray"))
    st.markdown(f":{color}[**{label}**]  ·  mode: `{res['mode']}`  ·  {res['timings'].get('total_ms', 0) / 1000:.1f}s")
    st.markdown(render_answer(res["answer"], res["sources"]))
    if res.get("clarifying_question"):
        st.info(f"Clarifying question: {res['clarifying_question']}")
    if res["sources"]:
        st.markdown("**Sources**")
        for s in res["sources"]:
            with st.expander(f"[{s['label']}] {s['doc_id']} — page {s['page']}"):
                st.write(s["text"])
    if compact:
        return
    if res["linked_entities"]:
        st.caption("Entities found in question: " + ", ".join(res["linked_entities"]))


# ---------------- sidebar ----------------
health = api("GET", "/health", timeout=10)
with st.sidebar:
    st.title("🕸️ KG-RAG Assistant")
    st.caption("Knowledge-graph + vector retrieval over your documents, with cited answers.")
    if health:
        st.success(f"Backend online · {health['chunks']} chunks · {health['entities']} entities")
        if not health["llm_configured"]:
            st.warning("No LLM API key configured on the server.")
    mode = st.radio("Retrieval mode", ["hybrid", "vector", "graph"],
                    help="hybrid = graph facts + vector chunks (default). vector = classic RAG. graph = graph only.")
    top_k = st.slider("Vector chunks (top-k)", 1, 10, 4)
    st.divider()
    st.caption("Answers are generated only from the indexed documents and may still contain errors. "
               "Always check the cited sources.")

tab_ask, tab_graph, tab_docs = st.tabs(["💬 Ask", "🕸️ Explore graph", "📄 Documents & pipeline"])

# ---------------- Ask ----------------
with tab_ask:
    examples = ["Which organization developed the architecture that BERT is based on?",
                "Which co-creator of AlexNet co-founded the organization that introduced GPT?",
                "Who proposed batch normalization?",
                "How many parameters does GPT-4 have?",
                "Which model won the ImageNet challenge?"]
    ex = st.selectbox("Try an example (or type your own below)", [""] + examples)
    question = st.text_area("Your question", value=ex, height=80, max_chars=1000)
    compare = st.checkbox("Compare all three retrieval modes side by side")
    if st.button("Ask", type="primary"):
        if len(question.strip()) < 3:
            st.warning("Please type a question (at least 3 characters).")
        elif compare:
            cols = st.columns(3)
            for col, m in zip(cols, ["vector", "graph", "hybrid"]):
                with col:
                    st.subheader(m)
                    with st.spinner(f"{m}..."):
                        r = api("POST", "/query", json={"question": question, "mode": m, "top_k": top_k})
                    if r:
                        show_result(r, compact=True)
                        st.caption(f"{len(r['retrieved_chunks'])} chunks · {len(r['graph_facts'])} graph facts")
        else:
            with st.spinner("Retrieving and generating answer..."):
                res = api("POST", "/query", json={"question": question, "mode": mode, "top_k": top_k})
            if res:
                left, right = st.columns([1.1, 1])
                with left:
                    show_result(res)
                with right:
                    st.markdown("**Knowledge subgraph used**")
                    draw_graph(res["subgraph"], highlight=res["linked_entities"], height=420)
                with st.expander(f"🔍 Retrieval details — {len(res['retrieved_chunks'])} chunks, {len(res['graph_facts'])} graph facts"):
                    st.markdown("**Graph facts** (hop distance from the question entities)")
                    if res["graph_facts"]:
                        st.dataframe([{"hop": f["hop"], "head": f["head"], "relation": f["relation"], "tail": f["tail"],
                                       "source": f["label"]} for f in res["graph_facts"]], width="stretch")
                    else:
                        st.write("None")
                    st.markdown("**Retrieved chunks**")
                    st.dataframe([{"label": c["label"], "via": c["via"], "score": round(c["score"], 3), "doc": c["doc_id"],
                                   "page": c["page"], "text": c["text"][:160] + "..."} for c in res["retrieved_chunks"]],
                                 width="stretch")
                    st.json(res["timings"])

# ---------------- Explore graph ----------------
with tab_graph:
    q = st.text_input("Search for an entity", placeholder="e.g. Transformer, Geoffrey Hinton, OpenAI")
    results = api("GET", "/graph/search", params={"q": q, "limit": 30}) or []
    if results:
        choice = st.selectbox("Entities (most connected first)", [f"{r['name']}  ·  {r['type']}  ·  {r['degree']} links" for r in results])
        hops = st.radio("Neighbourhood depth", [1, 2], horizontal=True)
        name = results[[f"{r['name']}  ·  {r['type']}  ·  {r['degree']} links" for r in results].index(choice)]["name"]
        ent = api("GET", "/graph/entity", params={"name": name, "hops": hops})
        if ent:
            st.markdown(f"### {ent['entity']}  `{ent['type']}`")
            if ent["aliases"]:
                st.caption("Also known as: " + ", ".join(ent["aliases"]))
            draw_graph(ent["subgraph"], highlight=[ent["entity"]], height=520)
            with st.expander(f"{len(ent['facts'])} facts"):
                st.dataframe([{"head": f["head"], "relation": f["relation"], "tail": f["tail"], "source chunk": f["chunk_id"]}
                              for f in ent["facts"]], width="stretch")
    else:
        st.info("No matching entities.")

# ---------------- Documents & pipeline ----------------
with tab_docs:
    stats = api("GET", "/stats")
    if stats:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Documents", len(stats["documents"]))
        c2.metric("Chunks", stats["chunks"])
        c3.metric("Entities", stats["graph"]["nodes"])
        c4.metric("Relations", stats["graph"]["edges"])
        a, b = st.columns(2)
        with a:
            st.markdown("**Documents (chunks)**")
            st.dataframe([{"document": d, "chunks": n} for d, n in stats["documents"].items()], width="stretch")
            st.markdown("**Entity types**")
            st.bar_chart(stats["graph"]["entity_types"])
        with b:
            st.markdown("**Most common relations**")
            st.dataframe([{"relation": k, "count": v} for k, v in stats["graph"]["top_relations"].items()], width="stretch")
            st.markdown("**Most connected entities**")
            st.dataframe(stats["graph"]["hubs"], width="stretch")

    st.divider()
    st.markdown("#### Add or replace a document (admin)")
    st.caption("Uploading a file with an existing name replaces the old version in both the vector index and the graph.")
    token = st.text_input("Admin token", type="password")
    up = st.file_uploader("PDF, TXT or MD (max 10 MB)", type=["pdf", "txt", "md"])
    if st.button("Ingest document", disabled=up is None):
        job = api("POST", "/documents", files={"file": (up.name, up.getvalue())}, headers={"X-Admin-Token": token})
        if job:
            bar = st.progress(0.0, text="Extracting entities and relations...")
            while True:
                time.sleep(1.5)
                job = api("GET", f"/jobs/{job['job_id']}")
                if not job:
                    break
                if job.get("total"):
                    bar.progress(job["progress"] / job["total"], text=f"Chunk {job['progress']}/{job['total']}")
                if job["state"] == "done":
                    st.success(f"Done: {job['result']}")
                    break
                if job["state"] == "failed":
                    st.error(job.get("error"))
                    break
    if stats and stats["documents"]:
        del_doc = st.selectbox("Remove a document", [""] + list(stats["documents"]))
        if st.button("Remove", disabled=not del_doc):
            r = api("DELETE", f"/documents/{del_doc}", headers={"X-Admin-Token": token})
            if r:
                st.success(f"Removed: {r}")
