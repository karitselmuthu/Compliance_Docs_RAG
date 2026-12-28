from src.retrieval import graph, retriever

POLICIES = {
    "BCP-001": "Business Continuity. Owner: Operational Resilience. The outage does not change the deadline in CMP-001. Cedar Vale Financial.",
    "CMP-001": "Complaint Handling. Owner: Customer Experience. Route conflicts to the Independent Review queue. Cedar Vale Financial.",
    "DAT-001": "Data Classification. Use Public, Internal and Restricted. Ask Data Governance. Cedar Vale Financial.",
    "SEC-001": "Incident Response. Exposure of a Restricted document goes to Security Operations. Cedar Vale Financial.",
    "IAM-001": "Access Control. Managers approve privileged access. Cedar Vale Financial.",
}
RECORDS = [(f"{d}_p1_c0", t, {"doc_id": d}) for d, t in POLICIES.items()]


def _hit(doc, score=0.6):
    return {"id": f"{doc}_p1_c0", "text": POLICIES[doc], "metadata": {"doc_id": doc}, "score": score}


def test_reference_edges_both_directions():
    g = graph.build_graph(RECORDS)
    assert "references CMP-001" in g["edges"]["BCP-001"]["CMP-001"]
    assert "referenced by BCP-001" in g["edges"]["CMP-001"]["BCP-001"]


def test_shared_entity_edges_and_boilerplate_dropped():
    g = graph.build_graph(RECORDS)
    assert "shares 'Restricted'" in g["edges"]["DAT-001"]["SEC-001"]
    # "Cedar Vale Financial" is in every policy, so it must not connect everything
    assert "IAM-001" not in g["edges"]["DAT-001"] and g["edges"]["IAM-001"] == {}


def test_neighbors_respects_hops():
    g = {"edges": {"A": {"B": ["r1"]}, "B": {"A": ["r1"], "C": ["r2"]}, "C": {"B": ["r2"]}}, "chunks": {}}
    assert graph.neighbors(["A"], 1, g) == [("B", "A r1")]
    assert graph.neighbors(["A"], 2, g) == [("B", "A r1"), ("C", "B r2")]


def _expand(hits, scores, monkeypatch, max_neighbors=2, floor=0.2):
    monkeypatch.setattr(graph.settings, "graph_hops", 1)
    monkeypatch.setattr(graph.settings, "graph_max_neighbors", max_neighbors)
    monkeypatch.setattr(graph.settings, "lexical_rescue_floor", floor)
    g = graph.build_graph(RECORDS)

    def score_fn(q, ids, where):
        return [{"id": i, "metadata": {"doc_id": i.split("_")[0]}, "distance": 1 - scores[i.split("_")[0]]} for i in ids]

    return graph.expand_with_graph(hits, "q", graph_fn=lambda: g, score_fn=score_fn)


def test_expansion_adds_related_policy_with_reason(monkeypatch):
    out = _expand([_hit("BCP-001")], {"CMP-001": 0.35}, monkeypatch)
    assert [h["metadata"]["doc_id"] for h in out] == ["BCP-001", "CMP-001"]
    assert out[1]["graph"] == "BCP-001 references CMP-001" and out[1]["score"] == 0.35


def test_expansion_skips_unrelated_low_score_neighbors(monkeypatch):
    out = _expand([_hit("DAT-001")], {"SEC-001": 0.1}, monkeypatch)
    assert [h["metadata"]["doc_id"] for h in out] == ["DAT-001"]  # 0.1 < floor


def test_empty_retrieval_is_never_expanded(monkeypatch):
    assert _expand([], {"CMP-001": 0.9}, monkeypatch) == []


def test_retrieve_applies_graph_only_when_enabled(monkeypatch):
    monkeypatch.setattr(retriever.settings, "knowledge_expansion", False)
    monkeypatch.setattr(retriever.settings, "similarity_threshold", 0.3)
    monkeypatch.setattr(retriever, "query_similar", lambda text, n_results=None, where=None:
                        [{"id": "BCP-001_p1_c0", "text": "t", "metadata": {"doc_id": "BCP-001"}, "distance": 0.4}])
    monkeypatch.setattr(retriever, "expand_with_graph", lambda hits, q, where: hits + [{"id": "x", "graph": "r"}])
    monkeypatch.setattr(retriever.settings, "graph_expansion", False)
    assert len(retriever.retrieve("q?", mode="standard")) == 1
    monkeypatch.setattr(retriever.settings, "graph_expansion", True)
    assert retriever.retrieve("q?", mode="standard")[-1]["graph"] == "r"
