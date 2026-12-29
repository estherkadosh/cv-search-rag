"""Run the gold questions with both retrieval modes. About 50 to 100 model calls.

Writes output/evaluation-<model>.json: totals, every answer and every retrieved passage.
The gpt-4o-mini run of 2026-12-16 is output/evaluation.json.
"""
import datetime
import json
import os
import re

from dotenv import load_dotenv

import rag

GOLD = rag.DATA_DIR / "gold_questions.json"


# 1- Score one question
def has_evidence(item, sources):
    """Was every passage that proves the answer retrieved?"""
    texts = [re.sub(r"\s+", " ", s.text) for s in sources]
    return all(any(e in t for t in texts) for e in item["evidence"])


def score(item, result):
    named = {c for c in rag.CANDIDATES.values() if c in result.answer}
    refused = result.status in {"refused_empty", "refused_model"}
    if not item["answerable"]:
        correct = refused
    else:
        correct = (result.status == "answered" and named == set(item["names"])
                   and all(x.lower() in result.answer.lower() for x in item["includes"]))
    return {
        "id": item["id"], "question": item["question"], "answerable": item["answerable"], "status": result.status,
        "correct": correct, "evidence_retrieved": has_evidence(item, result.sources),
        "repairs": result.repairs, "first_problems": result.first_problems, "answer": result.answer,
        "sources": [{"n": s.number, "candidate": s.candidate, "file": s.file, "page": s.page,
                     "text": s.text} for s in result.sources],
    }


# 2- Totals
def summarise(rows):
    yes = [r for r in rows if r["answerable"]]
    no = [r for r in rows if not r["answerable"]]
    drafted = [r for r in rows if r["status"] in {"answered", "rejected"} or r["first_problems"]]
    return {
        "questions": len(rows), "answerable": len(yes), "unanswerable": len(no),
        "evidence_retrieved": sum(r["evidence_retrieved"] for r in yes),
        "correct_answers": sum(r["correct"] for r in yes),
        "wrong_refusals": sum(r["status"].startswith("refused") for r in yes),
        "correct_refusals": sum(r["correct"] for r in no),
        "drafts": len(drafted),
        "drafts_passing_citation_checks_first_time": sum(not r["first_problems"] for r in drafted),
        "repaired": sum(r["status"] == "answered" and r["repairs"] > 0 for r in rows),
        "rejected": sum(r["status"] == "rejected" for r in rows),
    }


# 3- Main
def main():
    load_dotenv()
    store, chunks = rag.build_index()
    generate = rag.openai_generate()
    gold = json.loads(GOLD.read_text(encoding="utf-8"))
    model = os.getenv("CHAT_MODEL") or rag.DEFAULT_MODEL
    report = {"date": datetime.date.today().isoformat(), "model": model,
              "embeddings": rag.EMBED_MODEL, "chunks": chunks, "k": rag.K, "modes": {}}
    for mode in rag.MODES:
        rows = [score(q, rag.answer_question(q["question"], store, generate, mode)) for q in gold]
        report["modes"][mode] = {"summary": summarise(rows), "rows": rows}
        print(f"\n== {mode}\n" + json.dumps(report["modes"][mode]["summary"], indent=1))
        for r in rows:
            if not r["correct"]:
                print("BAD", r["id"], r["status"], "evidence" if r["evidence_retrieved"] else "NO EVIDENCE", "|",
                      r["question"], "|", r["answer"][:200])
    out = rag.ROOT / "output" / f"evaluation-{model}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
