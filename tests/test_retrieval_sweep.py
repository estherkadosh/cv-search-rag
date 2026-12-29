"""No index needed: the evidence check, the dropped-chunk count, and the saved sweep's own consistency."""
import json

import retrieval_sweep as rs


def test_evidence_needs_every_passage():
    assert rs.has_evidence(["Kubernetes", "Docker"], ["Docker and\nKubernetes"])
    assert not rs.has_evidence(["Kubernetes", "Go"], ["Kubernetes only"])


def test_dropped_counts_chunks_with_evidence():
    assert rs.dropped(["a Kubernetes", "b", "c"], ["b", "d"], ["Kubernetes"]) == {"dropped": 2, "dropped_with_evidence": 1}


def test_saved_sweep_is_consistent():
    s = json.loads(rs.OUTPUT.read_text(encoding="utf-8"))
    for k, row in s["mmr"].items():
        assert row["1.0"] == s["similarity"][k]  # lambda 1 is pure relevance
    assert s["similarity"][str(s["chunks_in_index"])] == 1.0  # k = every chunk retrieves everything
    assert s["summary"]["questions_losing_evidence"] == sum(d["similarity_has_evidence"] and not d["mmr_has_evidence"] for d in s["drops"])
