"""Retrieval only, no model calls: how often are the proving passages retrieved, by k and by the MMR weight lambda?
And which chunks does MMR drop that plain similarity keeps?

python retrieval_sweep.py [INDEX_DIR]    needs a local index (python build_index.py), writes output/retrieval_sweep.json
"""
import json
import re
import sys
from pathlib import Path

import rag

OUTPUT = rag.ROOT / "output" / "retrieval_sweep.json"
KS = (2, 3, 4, 6, 8, 10)
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)


# 1- Pure parts, tested without an index
def flat(text):
    return re.sub(r"\s+", " ", text)


def has_evidence(evidence, texts):
    texts = [flat(t) for t in texts]
    return all(any(e in t for t in texts) for e in evidence)


def dropped(similar, diverse, evidence):
    """Chunks similarity keeps and MMR drops, and how many of them hold a proving passage."""
    gone = [t for t in similar if t not in diverse]
    return {"dropped": len(gone), "dropped_with_evidence": sum(any(e in flat(t) for e in evidence) for t in gone)}


def share(rows):
    return round(sum(rows) / len(rows), 3) if rows else None


# 2- The sweep, on the answerable gold questions
def sweep(store, gold):
    items = [g for g in gold if g["answerable"]]
    vectors = {g["id"]: store.embeddings.embed_query(g["question"]) for g in items}
    out = {"questions": len(items), "fetch_k": rag.FETCH_K, "embed_model": rag.EMBED_MODEL, "similarity": {}, "mmr": {}, "drops": []}
    for k in KS:
        hits = [has_evidence(g["evidence"], [d.page_content for d in store.similarity_search_by_vector(vectors[g["id"]], k=k)]) for g in items]
        out["similarity"][str(k)] = share(hits)
        out["mmr"][str(k)] = {}
        for lam in LAMBDAS:
            hits = [has_evidence(g["evidence"], [d.page_content for d in store.max_marginal_relevance_search_by_vector(
                vectors[g["id"]], k=k, fetch_k=rag.FETCH_K, lambda_mult=lam)]) for g in items]
            out["mmr"][str(k)][str(lam)] = share(hits)
    for g in items:  # the shipped settings: k = 6, lambda = 0.5
        sim = [d.page_content for d in store.similarity_search_by_vector(vectors[g["id"]], k=rag.K)]
        mmr = [d.page_content for d in store.max_marginal_relevance_search_by_vector(
            vectors[g["id"]], k=rag.K, fetch_k=rag.FETCH_K, lambda_mult=rag.LAMBDA)]
        out["drops"].append({"id": g["id"], "question": g["question"], **dropped(sim, mmr, g["evidence"]),
                             "similarity_has_evidence": has_evidence(g["evidence"], sim), "mmr_has_evidence": has_evidence(g["evidence"], mmr)})
    d = out["drops"]
    out["summary"] = {"chunks_dropped": sum(x["dropped"] for x in d), "dropped_with_evidence": sum(x["dropped_with_evidence"] for x in d),
                      "questions_losing_evidence": sum(x["similarity_has_evidence"] and not x["mmr_has_evidence"] for x in d)}
    return out


def main(index_dir=None):
    if index_dir:
        rag.INDEX_DIR = Path(index_dir)
    gold = json.loads((rag.DATA_DIR / "gold_questions.json").read_text(encoding="utf-8"))
    out = sweep(rag.open_store(), gold) | {"chunks_in_index": rag.open_store()._collection.count()}
    OUTPUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return out


if __name__ == "__main__":
    o = main(sys.argv[1] if len(sys.argv) > 1 else None)
    print("similarity", o["similarity"])
    for k, row in o["mmr"].items():
        print("mmr k", k, row)
    print(o["summary"])
