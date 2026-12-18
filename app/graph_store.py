"""Stage 3c: the knowledge graph itself (NetworkX MultiDiGraph).

Nodes  = canonical entities   {name, type, aliases, chunks: [chunk_ids where mentioned]}
Edges  = relationships         {relation, chunk_id}   (MultiDiGraph -> several relations
                                                        between the same pair are allowed)

Entity resolution ("BERT", "bert", "the BERT model" -> one node) happens in `canonical_key`
plus an alias table, and an optional fuzzy match for near-identical spellings.
"""
import json
import re

import networkx as nx
import numpy as np
from rapidfuzz import fuzz

from app import config
from app.embeddings import embed

STOP_PREFIXES = ("the ", "a ", "an ")
STOPWORDS = set("""a an the of in on at to for from by with and or is are was were be been which who whom whose what
when where why how did does do that this these those it its as into about than then their there they both each
one used use model models introduced developed created proposed""".split())


def canonical_key(name: str) -> str:
    s = name.lower().strip()
    s = re.sub(r"\s*\([^)]*\)", "", s)           # drop "(LSTM)"-style parentheticals
    s = re.sub(r"[\"'`’]", "", s)
    s = re.sub(r"[^a-z0-9+#.\- ]+", " ", s)
    for p in STOP_PREFIXES:
        if s.startswith(p):
            s = s[len(p):]
    s = re.sub(r"\s+", " ", s).strip(" .-")
    return s


class GraphStore:
    def __init__(self):
        self.g = nx.MultiDiGraph()
        self.alias = {}          # alias key -> node key
        self._node_keys = None   # cache for entity linking
        self._node_vecs = None

    # ---------------- entity resolution ----------------
    def resolve(self, name: str, create=True, etype="Other"):
        key = canonical_key(name)
        if not key:
            return None
        if key in self.g:
            return key
        if key in self.alias:
            return self.alias[key]
        # paren acronym, e.g. "Long Short-Term Memory (LSTM)" -> try "lstm" as alias
        m = re.search(r"\(([^)]+)\)", name)
        if m and canonical_key(m.group(1)) in self.alias:
            return self.alias[canonical_key(m.group(1))]
        # fuzzy: catches "ResNet-50 model" vs "ResNet 50 model", plurals, etc.
        if len(key) >= 5:
            for other in self.g.nodes:
                if abs(len(other) - len(key)) <= 2 and fuzz.ratio(key, other) >= 93:
                    self.alias[key] = other
                    return other
        if not create:
            return None
        self.g.add_node(key, name=name.strip(), type=etype, aliases=[], chunks=[])
        if m:
            self._add_alias(key, m.group(1))
        self._node_keys = None
        return key

    def _add_alias(self, node_key, alias):
        ak = canonical_key(alias)
        if ak and ak != node_key and ak not in self.g:
            self.alias[ak] = node_key
            if alias not in self.g.nodes[node_key]["aliases"]:
                self.g.nodes[node_key]["aliases"].append(alias)

    # ---------------- building ----------------
    def add_extraction(self, extraction, chunk_id):
        """Merge one chunk's {entities, triples} into the graph."""
        for e in extraction.get("entities", []):
            key = self.resolve(e["name"], etype=e.get("type", "Other"))
            if key is None:
                continue
            node = self.g.nodes[key]
            if node.get("type") == "Other" and e.get("type", "Other") != "Other":
                node["type"] = e["type"]
            for a in e.get("aliases", []):
                self._add_alias(key, a)
            if chunk_id not in node["chunks"]:
                node["chunks"].append(chunk_id)
        added = 0
        for t in extraction.get("triples", []):
            h, tl = self.resolve(t["head"]), self.resolve(t["tail"])
            if not h or not tl or h == tl:
                continue
            for k in (h, tl):
                if chunk_id not in self.g.nodes[k]["chunks"]:
                    self.g.nodes[k]["chunks"].append(chunk_id)
            # skip exact duplicates (same pair, relation and source)
            existing = self.g.get_edge_data(h, tl) or {}
            if any(d["relation"] == t["relation"] and d["chunk_id"] == chunk_id for d in existing.values()):
                continue
            self.g.add_edge(h, tl, relation=t["relation"], chunk_id=chunk_id)
            added += 1
        self._node_keys = None
        return added

    def remove_document(self, doc_id):
        """Delete every edge/mention that came from this document; drop orphan nodes."""
        prefix = f"{doc_id}::"
        edges = [(u, v, k) for u, v, k, d in self.g.edges(keys=True, data=True) if d["chunk_id"].startswith(prefix)]
        self.g.remove_edges_from(edges)
        orphans = []
        for n, d in self.g.nodes(data=True):
            d["chunks"] = [c for c in d["chunks"] if not c.startswith(prefix)]
            if not d["chunks"] and self.g.degree(n) == 0:
                orphans.append(n)
        self.g.remove_nodes_from(orphans)
        self.alias = {a: n for a, n in self.alias.items() if n in self.g}
        self._node_keys = None
        return len(edges)

    # ---------------- entity linking (question -> nodes) ----------------
    def link_entities(self, question: str, max_entities=5):
        """Find graph nodes mentioned in a question.
        1) exact word-boundary match of node names / aliases
        2) otherwise, embedding similarity between the question's n-grams and node names."""
        q = " " + canonical_key(question) + " "
        found = []
        candidates = list(self.g.nodes) + list(self.alias)
        for cand in sorted(candidates, key=len, reverse=True):  # longest first
            if len(cand) < 2:
                continue
            if re.search(r"(?<![a-z0-9])" + re.escape(cand) + r"(?![a-z0-9])", q):
                node = self.alias.get(cand, cand)
                if node not in found and not any(cand in f for f in found if f != node):
                    found.append(node)
        if found:
            return found[:max_entities]
        return [n for n, _ in self.semantic_link(question, k=3)]

    def semantic_link(self, question, k=3):
        if self.g.number_of_nodes() == 0:
            return []
        if self._node_keys is None:
            self._node_keys = list(self.g.nodes)
            self._node_vecs = embed([self.g.nodes[n]["name"] for n in self._node_keys])
        words = re.findall(r"[A-Za-z0-9\-+#.]+", question)
        grams = {" ".join(words[i:i + n]) for n in (1, 2, 3) for i in range(len(words) - n + 1)}
        grams = [g for g in grams if len(g) > 2 and not all(w.lower() in STOPWORDS for w in g.split())]
        if not grams:
            return []
        sims = embed(grams) @ self._node_vecs.T          # (grams, nodes)
        best = sims.max(axis=0)
        order = np.argsort(-best)[:k]
        return [(self._node_keys[i], float(best[i])) for i in order if best[i] >= config.ENTITY_MATCH_THRESHOLD]

    # ---------------- retrieval ----------------
    def neighbourhood(self, seeds, hops=None, max_facts=None):
        """Breadth-first walk out to `hops` from the seed entities, collecting facts.
        Facts close to the seeds come first; graph is treated as undirected for walking."""
        hops = config.GRAPH_HOPS if hops is None else hops
        max_facts = max_facts or config.MAX_GRAPH_FACTS
        facts, seen_edges = [], set()
        frontier, visited = list(seeds), set(seeds)
        for depth in range(1, hops + 1):
            nxt = []
            for n in frontier:
                edges = list(self.g.out_edges(n, keys=True, data=True)) + list(self.g.in_edges(n, keys=True, data=True))
                for u, v, k, d in edges:
                    if (u, v, k) in seen_edges:
                        continue
                    seen_edges.add((u, v, k))
                    facts.append({
                        "head": self.g.nodes[u]["name"], "relation": d["relation"],
                        "tail": self.g.nodes[v]["name"], "chunk_id": d["chunk_id"],
                        "hop": depth, "head_key": u, "tail_key": v,
                    })
                    other = v if u == n else u
                    if other not in visited:
                        visited.add(other)
                        nxt.append(other)
                    if len(facts) >= max_facts:
                        return facts
            frontier = nxt
        return facts

    def subgraph_json(self, keys):
        keys = [k for k in keys if k in self.g]
        sub = self.g.subgraph(keys)
        return {
            "nodes": [{"id": n, "label": d["name"], "type": d.get("type", "Other")} for n, d in sub.nodes(data=True)],
            "edges": [{"source": u, "target": v, "relation": d["relation"]} for u, v, d in sub.edges(data=True)],
        }

    def stats(self):
        types = {}
        for _, d in self.g.nodes(data=True):
            types[d.get("type", "Other")] = types.get(d.get("type", "Other"), 0) + 1
        rels = {}
        for _, _, d in self.g.edges(data=True):
            rels[d["relation"]] = rels.get(d["relation"], 0) + 1
        top_rel = sorted(rels.items(), key=lambda x: -x[1])[:10]
        hubs = sorted(self.g.degree, key=lambda x: -x[1])[:10]
        return {
            "nodes": self.g.number_of_nodes(), "edges": self.g.number_of_edges(),
            "entity_types": types, "top_relations": dict(top_rel),
            "hubs": [{"entity": self.g.nodes[n]["name"], "degree": d} for n, d in hubs],
        }

    # ---------------- persistence ----------------
    def save(self, directory=None):
        d = directory or config.INDEX_DIR
        d.mkdir(parents=True, exist_ok=True)
        data = {"graph": nx.node_link_data(self.g, edges="links"), "alias": self.alias}
        (d / "graph.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def load(self, directory=None):
        d = directory or config.INDEX_DIR
        f = d / "graph.json"
        if f.exists():
            data = json.loads(f.read_text(encoding="utf-8"))
            self.g = nx.node_link_graph(data["graph"], directed=True, multigraph=True, edges="links")
            self.alias = data.get("alias", {})
        self._node_keys = None
        return self
